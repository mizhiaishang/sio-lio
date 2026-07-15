from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("semantic_lio_fusion")
    nav2_params = PathJoinSubstitution([pkg_share, "config", "nav2", "nav2_params.yaml"])
    nav2_launch = PathJoinSubstitution([FindPackageShare("nav2_bringup"), "launch", "navigation_launch.py"])

    use_sim_time = LaunchConfiguration("use_sim_time")
    start_nav2 = LaunchConfiguration("start_nav2")
    cmd_vel_topic = LaunchConfiguration("cmd_vel_topic")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("scan_topic", default_value="/smart_car/scan"),
            DeclareLaunchArgument("cmd_vel_topic", default_value="/smart_car/cmd_vel"),
            DeclareLaunchArgument("odom_topic", default_value="/smart_car/odom"),
            DeclareLaunchArgument("robot_base_frame", default_value="smart_car/base_link"),
            DeclareLaunchArgument("global_frame", default_value="world"),
            DeclareLaunchArgument("start_nav2", default_value="true"),
            DeclareLaunchArgument("autostart", default_value="true"),
            DeclareLaunchArgument("global_map_topic", default_value="/semantic_lio_fusion/lio_occupancy_grid"),
            DeclareLaunchArgument("nav2_params_file", default_value=nav2_params),
            GroupAction(
                condition=IfCondition(start_nav2),
                actions=[
                    SetRemap(src="/cmd_vel", dst=cmd_vel_topic),
                    SetRemap(src="cmd_vel", dst=cmd_vel_topic),
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(nav2_launch),
                        launch_arguments={
                            "use_sim_time": use_sim_time,
                            "autostart": LaunchConfiguration("autostart"),
                            "params_file": LaunchConfiguration("nav2_params_file"),
                        }.items(),
                    ),
                ],
            ),
        ]
    )
