#!/usr/bin/env python3
"""Create a smart_car SDF with real Gazebo sensors and optional drive modes.

The generator keeps the original camera/IMU/LaserScan/depth sensors. The
generated model stays scan-only so the lightweight mapper is the only active
grid builder. It can either:

* build a physics-driven differential-drive model; or
* build a wheel-less kinematic model for direct cmd_vel control.
"""

from __future__ import annotations

import argparse
from pathlib import Path


IMU_SENSOR_PLUGIN = """\
        <plugin name="imu_controller" filename="libgazebo_ros_imu_sensor.so">
          <ros>
            <remapping>~/out:=/smart_car/imu</remapping>
          </ros>
          <frame_name>smart_car/imu_link</frame_name>
        </plugin>
"""

FRONT_CAMERA_PLUGIN = """\
        <plugin name="front_camera_controller" filename="libgazebo_ros_camera.so">
          <ros>
            <remapping>smart_car/front_camera/image_raw:=/smart_car/front_camera/image_raw</remapping>
            <remapping>smart_car/front_camera/camera_info:=/smart_car/front_camera/camera_info</remapping>
          </ros>
          <camera_name>smart_car/front_camera</camera_name>
          <frame_name>smart_car/front_camera_link</frame_name>
        </plugin>
"""

LASER_PLUGIN = """\
        <plugin name="laser_controller" filename="libgazebo_ros_ray_sensor.so">
          <ros>
            <remapping>~/out:=/smart_car/scan</remapping>
          </ros>
          <output_type>sensor_msgs/LaserScan</output_type>
          <frame_name>smart_car/lidar_link</frame_name>
        </plugin>
"""

DEPTH_CAMERA_PLUGIN = """\
        <plugin name="depth_camera_controller" filename="libgazebo_ros_camera.so">
          <ros>
            <remapping>smart_car/depth_camera/image_raw:=/smart_car/depth_camera/rgb/image_raw</remapping>
            <remapping>smart_car/depth_camera/camera_info:=/smart_car/depth_camera/rgb/camera_info</remapping>
            <remapping>smart_car/depth_camera/depth/image_raw:=/smart_car/depth_camera/depth/image_raw</remapping>
            <remapping>smart_car/depth_camera/depth/camera_info:=/smart_car/depth_camera/depth/camera_info</remapping>
            <remapping>smart_car/depth_camera/points:=/smart_car/depth_camera/depth/points</remapping>
          </ros>
          <camera_name>smart_car/depth_camera</camera_name>
          <frame_name>smart_car/depth_camera_link</frame_name>
          <min_depth>0.2</min_depth>
          <max_depth>30.0</max_depth>
        </plugin>
"""

DIFF_DRIVE_PLUGIN = """\
    <plugin name="smart_car_diff_drive" filename="libgazebo_ros_diff_drive.so">
      <ros>
        <namespace>/smart_car</namespace>
        <remapping>cmd_vel:=cmd_vel</remapping>
        <remapping>odom:=odom</remapping>
      </ros>
      <left_joint>left_wheel_joint</left_joint>
      <right_joint>right_wheel_joint</right_joint>
      <wheel_separation>0.50</wheel_separation>
      <wheel_diameter>0.16</wheel_diameter>
      <max_wheel_acceleration>2.0</max_wheel_acceleration>
      <max_wheel_torque>12.0</max_wheel_torque>
      <publish_odom>true</publish_odom>
      <publish_odom_tf>false</publish_odom_tf>
      <publish_wheel_tf>false</publish_wheel_tf>
      <odometry_frame>smart_car/odom</odometry_frame>
      <robot_base_frame>smart_car/base_link</robot_base_frame>
    </plugin>
"""


def insert_after(text: str, needle: str, addition: str) -> str:
    pos = text.find(needle)
    if pos < 0:
        raise RuntimeError("could not find SDF fragment: %s" % needle[:80])
    pos += len(needle)
    return text[:pos] + addition + text[pos:]


def replace_required(text: str, old: str, new: str) -> str:
    if old not in text:
        raise RuntimeError("could not find SDF fragment: %s" % old[:80])
    return text.replace(old, new, 1)


def add_collision_after_visual(text: str, link_name: str, collision_xml: str) -> str:
    link_marker = '    <link name="%s">' % link_name
    link_start = text.find(link_marker)
    if link_start < 0:
        raise RuntimeError("could not find link: %s" % link_name)
    next_link = text.find("\n    <link ", link_start + len(link_marker))
    next_joint = text.find("\n    <joint ", link_start + len(link_marker))
    candidates = [pos for pos in (next_link, next_joint) if pos >= 0]
    link_end = min(candidates) if candidates else len(text)
    chunk = text[link_start:link_end]
    if "<collision " in chunk:
        return text
    visual_end_rel = chunk.find("      </visual>")
    if visual_end_rel < 0:
        raise RuntimeError("could not find first visual end in link: %s" % link_name)
    insert_pos = link_start + visual_end_rel + len("      </visual>")
    return text[:insert_pos] + "\n" + collision_xml.rstrip("\n") + text[insert_pos:]


def set_link_gravity(text: str, link_name: str, enabled: bool) -> str:
    link_marker = '    <link name="%s">' % link_name
    link_start = text.find(link_marker)
    if link_start < 0:
        raise RuntimeError("could not find link: %s" % link_name)
    next_link = text.find("\n    <link ", link_start + len(link_marker))
    next_joint = text.find("\n    <joint ", link_start + len(link_marker))
    candidates = [pos for pos in (next_link, next_joint) if pos >= 0]
    link_end = min(candidates) if candidates else len(text)
    chunk = text[link_start:link_end]
    old = "<gravity>false</gravity>" if enabled else "<gravity>true</gravity>"
    new = "<gravity>true</gravity>" if enabled else "<gravity>false</gravity>"
    if old not in chunk:
        return text
    rel = chunk.find(old)
    pos = link_start + rel
    return text[:pos] + new + text[pos + len(old) :]


def set_link_kinematic(text: str, link_name: str, enabled: bool) -> str:
    link_marker = '    <link name="%s">' % link_name
    link_start = text.find(link_marker)
    if link_start < 0:
        raise RuntimeError("could not find link: %s" % link_name)
    next_link = text.find("\n    <link ", link_start + len(link_marker))
    next_joint = text.find("\n    <joint ", link_start + len(link_marker))
    candidates = [pos for pos in (next_link, next_joint) if pos >= 0]
    link_end = min(candidates) if candidates else len(text)
    chunk = text[link_start:link_end]
    new_line = "<kinematic>true</kinematic>" if enabled else "<kinematic>false</kinematic>"
    if "<kinematic>true</kinematic>" in chunk or "<kinematic>false</kinematic>" in chunk:
        chunk = chunk.replace("<kinematic>true</kinematic>", new_line, 1)
        chunk = chunk.replace("<kinematic>false</kinematic>", new_line, 1)
        return text[:link_start] + chunk + text[link_end:]
    gravity_tag = None
    for candidate in ("<gravity>false</gravity>", "<gravity>true</gravity>"):
        if candidate in chunk:
            gravity_tag = candidate
            break
    if gravity_tag is not None:
        insert_pos = link_start + chunk.find(gravity_tag) + len(gravity_tag)
    else:
        insert_pos = text.find("\n", link_start)
        if insert_pos < 0:
            insert_pos = link_start + len(link_marker)
    insertion = "\n      %s" % new_line
    return text[:insert_pos] + insertion + text[insert_pos:]


def remove_named_top_level_element(text: str, tag: str, name: str, required: bool = True) -> str:
    start_marker = f'    <{tag} name="{name}"'
    start = text.find(start_marker)
    if start < 0:
        if not required:
            return text
        raise RuntimeError("could not remove %s named %s" % (tag, name))
    line_start = text.rfind("\n", 0, start)
    if line_start < 0:
        line_start = 0
    else:
        line_start += 1
    end_marker = f"\n    </{tag}>"
    end = text.find(end_marker, start)
    if end < 0:
        raise RuntimeError("could not find closing tag for %s named %s" % (tag, name))
    end += len(end_marker)
    if end < len(text) and text[end] == "\n":
        end += 1
    return text[:line_start] + text[end:]


def remove_named_element(text: str, tag: str, name: str, required: bool = True) -> str:
    start_marker = f'<{tag} name="{name}"'
    start = text.find(start_marker)
    if start < 0:
        if not required:
            return text
        raise RuntimeError("could not remove %s named %s" % (tag, name))
    line_start = text.rfind("\n", 0, start)
    if line_start < 0:
        line_start = 0
    else:
        line_start += 1
    end_marker = f"</{tag}>"
    end = text.find(end_marker, start)
    if end < 0:
        raise RuntimeError("could not find closing tag for %s named %s" % (tag, name))
    end += len(end_marker)
    if end < len(text) and text[end] == "\n":
        end += 1
    return text[:line_start] + text[end:]


def replace_named_element(text: str, tag: str, name: str, replacement: str, required: bool = True) -> str:
    start_marker = f'<{tag} name="{name}"'
    start = text.find(start_marker)
    if start < 0:
        if not required:
            return text
        raise RuntimeError("could not replace %s named %s" % (tag, name))
    line_start = text.rfind("\n", 0, start)
    if line_start < 0:
        line_start = 0
    else:
        line_start += 1
    end_marker = f"</{tag}>"
    end = text.find(end_marker, start)
    if end < 0:
        raise RuntimeError("could not find closing tag for %s named %s" % (tag, name))
    end += len(end_marker)
    if end < len(text) and text[end] == "\n":
        end += 1
    return text[:line_start] + replacement.rstrip("\n") + "\n" + text[end:]


def configure_ros2_sensor_plugins(text: str) -> str:
    replacements = (
        ("imu_controller", IMU_SENSOR_PLUGIN),
        ("front_camera_controller", FRONT_CAMERA_PLUGIN),
        ("laser_controller", LASER_PLUGIN),
        ("depth_camera_controller", DEPTH_CAMERA_PLUGIN),
    )
    for name, replacement in replacements:
        text = replace_named_element(text, "plugin", name, replacement, required=False)
    return text


def configure_lidar_mode(text: str, lidar_mode: str) -> str:
    if lidar_mode != "scan_only":
        raise RuntimeError("unsupported lidar mode: %s" % lidar_mode)
    return remove_named_element(text, "sensor", "block_lidar_16line", required=False)


def force_camera_range(text: str, max_range_m: float = 30.0) -> str:
    """Keep RGB-D camera rendering and depth pointcloud range long enough."""
    max_range = "%.1f" % float(max_range_m)
    replacements = (
        ("<far>8.0</far>", f"<far>{max_range}</far>"),
        ("<far>8</far>", f"<far>{max_range}</far>"),
        ("<far>10.0</far>", f"<far>{max_range}</far>"),
        ("<far>10</far>", f"<far>{max_range}</far>"),
        ("<pointCloudCutoffMax>8.0</pointCloudCutoffMax>", f"<pointCloudCutoffMax>{max_range}</pointCloudCutoffMax>"),
        ("<pointCloudCutoffMax>8</pointCloudCutoffMax>", f"<pointCloudCutoffMax>{max_range}</pointCloudCutoffMax>"),
        ("<pointCloudCutoffMax>10.0</pointCloudCutoffMax>", f"<pointCloudCutoffMax>{max_range}</pointCloudCutoffMax>"),
        ("<pointCloudCutoffMax>10</pointCloudCutoffMax>", f"<pointCloudCutoffMax>{max_range}</pointCloudCutoffMax>"),
    )
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def make_sensor_only_model(text: str) -> str:
    for link_name in ("left_wheel", "right_wheel", "caster"):
        text = remove_named_top_level_element(text, "link", link_name, required=False)
    for joint_name in ("left_wheel_joint", "right_wheel_joint", "caster_joint"):
        text = remove_named_top_level_element(text, "joint", joint_name, required=False)
    text = configure_ros2_sensor_plugins(text)
    text = set_link_kinematic(text, "base_link", True)
    text = add_collision_after_visual(
        text,
        "base_link",
        """      <collision name="base_collision">
        <pose>0.0 0 0.0 0 0 0</pose>
        <geometry>
          <box>
            <size>0.42 0.34 0.12</size>
          </box>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>0.8</mu>
              <mu2>0.8</mu2>
            </ode>
          </friction>
        </surface>
      </collision>""",
    )
    text = add_collision_after_visual(
        text,
        "front_bumper",
        """      <collision name="front_bumper_collision">
        <geometry>
          <box>
            <size>0.04 0.44 0.08</size>
          </box>
        </geometry>
      </collision>""",
    )
    return text


def make_physics_drive_model(text: str) -> str:
    # Only the drive chassis participates in Gazebo dynamics. Fixed sensor links
    # stay non-gravity links to avoid injecting small inertial/contact jitter into
    # the IMU during startup.
    for link_name in ("base_link", "left_wheel", "right_wheel", "caster"):
        text = set_link_gravity(text, link_name, True)
    text = configure_ros2_sensor_plugins(text)
    # Put the drive axle slightly behind the center of mass and the passive
    # caster in front. The source visual model had the caster behind and the
    # wheel axle on the centerline, which makes the chassis pitch-marginal in
    # Gazebo and injects artificial IMU motion even at zero cmd_vel.
    text = replace_required(
        text,
        '<link name="left_wheel">\n      <pose>0 0.25 0.08 1.570796 0 0</pose>',
        '<link name="left_wheel">\n      <pose>-0.10 0.25 0.08 1.570796 0 0</pose>',
    )
    text = replace_required(
        text,
        '<link name="right_wheel">\n      <pose>0 -0.25 0.08 1.570796 0 0</pose>',
        '<link name="right_wheel">\n      <pose>-0.10 -0.25 0.08 1.570796 0 0</pose>',
    )
    text = replace_required(
        text,
        '<link name="caster">\n      <pose>-0.25 0 0.045 0 0 0</pose>',
        '<link name="caster">\n      <pose>0.25 0 0.045 0 0 0</pose>',
    )
    text = add_collision_after_visual(
        text,
        "base_link",
        """      <collision name="base_collision">
        <pose>0.0 0 0.0 0 0 0</pose>
        <geometry>
          <box>
            <size>0.42 0.34 0.12</size>
          </box>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>0.8</mu>
              <mu2>0.8</mu2>
            </ode>
          </friction>
        </surface>
      </collision>""",
    )
    text = add_collision_after_visual(
        text,
        "front_bumper",
        """      <collision name="front_bumper_collision">
        <geometry>
          <box>
            <size>0.04 0.44 0.08</size>
          </box>
        </geometry>
      </collision>""",
    )
    wheel_collision = """      <collision name="collision">
        <geometry>
          <cylinder>
            <radius>0.08</radius>
            <length>0.055</length>
          </cylinder>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>1.2</mu>
              <mu2>1.2</mu2>
            </ode>
          </friction>
        </surface>
      </collision>"""
    text = add_collision_after_visual(text, "left_wheel", wheel_collision)
    text = add_collision_after_visual(text, "right_wheel", wheel_collision)
    text = add_collision_after_visual(
        text,
        "caster",
        """      <collision name="collision">
        <geometry>
          <sphere>
            <radius>0.045</radius>
          </sphere>
        </geometry>
        <surface>
          <friction>
            <ode>
              <mu>0.05</mu>
              <mu2>0.05</mu2>
            </ode>
          </friction>
        </surface>
      </collision>""",
    )
    text = replace_required(
        text,
        """    <joint name="left_wheel_joint" type="fixed">
      <parent>base_link</parent>
      <child>left_wheel</child>
    </joint>""",
        """    <joint name="left_wheel_joint" type="revolute">
      <parent>base_link</parent>
      <child>left_wheel</child>
      <axis>
        <xyz>0 1 0</xyz>
        <limit>
          <lower>-1e16</lower>
          <upper>1e16</upper>
        </limit>
        <dynamics>
          <damping>0.01</damping>
          <friction>0.0</friction>
        </dynamics>
      </axis>
    </joint>""",
    )
    text = replace_required(
        text,
        """    <joint name="right_wheel_joint" type="fixed">
      <parent>base_link</parent>
      <child>right_wheel</child>
    </joint>""",
        """    <joint name="right_wheel_joint" type="revolute">
      <parent>base_link</parent>
      <child>right_wheel</child>
      <axis>
        <xyz>0 1 0</xyz>
        <limit>
          <lower>-1e16</lower>
          <upper>1e16</upper>
        </limit>
        <dynamics>
          <damping>0.01</damping>
          <friction>0.0</friction>
        </dynamics>
      </axis>
    </joint>""",
    )
    if "smart_car_diff_drive" not in text:
        marker = "\n  </model>"
        pos = text.rfind(marker)
        if pos < 0:
            raise RuntimeError("could not find closing model tag for diff-drive plugin insertion")
        text = text[:pos] + "\n" + DIFF_DRIVE_PLUGIN + text[pos:]
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        default="/mnt/zhuanyi/WMNavigation_Worktree/workspaces/gazebo_office_validation/nonlight_models/smart_car/model.sdf",
    )
    parser.add_argument(
        "--output",
        default="/mnt/zhuanyi/WMNavigation_Worktree/workspaces/gazebo_office_validation/nonlight_models/smart_car/model.sdf",
    )
    parser.add_argument(
        "--drive-mode",
        choices=["gazebo_diff_drive", "sensor_only"],
        default="sensor_only",
        help="gazebo_diff_drive uses libgazebo_ros_diff_drive; sensor_only creates a wheel-less kinematic model.",
    )
    parser.add_argument(
        "--lidar-mode",
        choices=["scan_only"],
        default="scan_only",
        help="scan_only keeps /smart_car/scan as the sole lidar source.",
    )
    args = parser.parse_args()
    source = Path(args.source)
    output = Path(args.output)
    text = source.read_text(encoding="utf-8")
    text = configure_lidar_mode(text, args.lidar_mode)
    text = force_camera_range(text, 30.0)
    if args.drive_mode == "gazebo_diff_drive":
        text = make_physics_drive_model(text)
    else:
        text = make_sensor_only_model(text)
    text = force_camera_range(text, 30.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    config = output.parent / "model.config"
    config.write_text(
        """<?xml version="1.0"?>
<model>
  <name>smart_car_nonlight</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <author><name>semantic_lio_fusion</name></author>
  <description>smart_car with Gazebo native scan/depth sensors for lightweight mapping.</description>
</model>
""",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
