#!/usr/bin/env python3
"""Online RGB-D semantic observer for unknown-environment demos.

The patrol validation path can use Gazebo semantic priors. Unknown-environment
mode should not. This node keeps the semantic map blank at startup and then
adds observed objects into SceneGraphStore from live RGB-D frames.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import rospy
import tf.transformations as tft
from nav_msgs.msg import Odometry
from PIL import Image as PILImage
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))
WORKTREE_OFFICE_WS = WORKTREE_ROOT / "workspaces" / "gazebo_office_validation"
EXTERNAL_DEPS_ROOT = Path(os.environ.get("EXTERNAL_DEPS_ROOT", WORKTREE_ROOT / "deps"))

from semantic_lio_fusion.domain import (  # noqa: E402
    BBox3D,
    CameraIntrinsics,
    ClassCandidate,
    FeatureRef,
    ObjectNode,
    ObjectQuality,
    SceneGraph,
    SceneGraphVersion,
    SemanticKeyframe,
)
from semantic_lio_fusion.geometry.transforms import Transform3D  # noqa: E402
from semantic_lio_fusion.io import save_keyframes_json  # noqa: E402
from semantic_lio_fusion.navigation.ros_adapters import image_msg_to_rgb_array  # noqa: E402
from semantic_lio_fusion.perception import (  # noqa: E402
    BackendUnavailable,
    Detection2D,
    GroundedSAMServiceBackend,
    is_excluded_label,
    normalize_label,
    parse_classes,
)
from semantic_lio_fusion.semantics.conceptgraph_native import (  # noqa: E402
    NativeConceptGraphBatchRunner,
    NativeConceptGraphConfig,
)
from semantic_lio_fusion.store.scene_graph_store import SceneGraphStore  # noqa: E402


@dataclass
class Observation3D:
    detection: Detection2D
    centroid_map: Tuple[float, float, float]
    pointcloud: np.ndarray
    bbox_map: BBox3D
    depth_m: float


class OnlineSemanticObserver:
    def __init__(self) -> None:
        self.store_root = Path(
            rospy.get_param(
                "~scene_graph_store_root",
                str(WORKTREE_OFFICE_WS / "semantic_lio_store" / "scene_graph"),
            )
        )
        self.rgb_topic = rospy.get_param("~rgb_topic", "/smart_car/depth_camera/rgb/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/smart_car/depth_camera/depth/image_raw")
        self.camera_info_topic = rospy.get_param(
            "~camera_info_topic", "/smart_car/depth_camera/depth/camera_info"
        )
        self.odom_topic = rospy.get_param("~odom_topic", "/smart_car/odom")
        self.map_frame = rospy.get_param("~map_frame", "world")
        self.camera_frame = rospy.get_param("~camera_frame", "smart_car/depth_camera_link")
        self.graph_id = rospy.get_param("~graph_id", "online_semantic_observations")

        self.interval_sec = float(rospy.get_param("~interval_sec", 8.0))
        self.segmentation_interval_sec = float(rospy.get_param("~segmentation_interval_sec", 12.0))
        self.force_segmentation_every_frame = parse_bool(rospy.get_param("~force_segmentation_every_frame", False))
        self.segmentation_first_frame = parse_bool(rospy.get_param("~segmentation_first_frame", False))
        self.min_confidence = float(rospy.get_param("~min_confidence", 0.45))
        self.bbox_min_confidence = float(rospy.get_param("~bbox_min_confidence", 0.50))
        self.perception_backend_name = "conceptgraph_native"
        self.perception_classes = rospy.get_param(
            "~perception_classes",
            "chair,table,desk,cabinet,refrigerator,microwave,coffee_maker,whiteboard,monitor,plant,sink,printer,trash_can,sofa",
        )
        self.merge_distance_m = float(rospy.get_param("~merge_distance_m", 1.0))
        self.default_object_size_xy = float(rospy.get_param("~default_object_size_xy", 0.55))
        self.default_object_size_z = float(rospy.get_param("~default_object_size_z", 0.75))
        self.depth_min_m = float(rospy.get_param("~depth_min_m", 0.20))
        self.depth_max_m = float(rospy.get_param("~depth_max_m", 30.0))
        self.max_object_points = int(rospy.get_param("~max_object_points", 2500))
        self.fallback_horizontal_fov = float(rospy.get_param("~fallback_horizontal_fov", 1.047))
        self.camera_offset_xyz = tuple(
            float(v) for v in rospy.get_param("~base_to_depth_camera_xyz", [0.34, 0.0, 0.06])
        )
        self.run_once = parse_bool(rospy.get_param("~run_once", False))
        self.log_dir = Path(
            rospy.get_param(
                "~log_dir",
                str(WORKTREE_OFFICE_WS / "online_semantic_observer_logs"),
            )
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.object_cloud_dir = self.store_root.parent / "online_semantic_objects" / "object_clouds"
        self.object_cloud_dir.mkdir(parents=True, exist_ok=True)
        self.native_live_detection_enabled = parse_bool(
            rospy.get_param("~conceptgraph_native_live_detection", True)
        )
        self.native_live_detection_backend_name = "grounded_sam"
        self.native_last_live_status: Dict[str, object] = {}
        self.native_workspace_root = Path(
            rospy.get_param(
                "~conceptgraph_native_workspace_root",
                str(self.store_root.parent / "conceptgraph_native_online"),
            )
        )
        self.native_scene_id = str(rospy.get_param("~conceptgraph_native_scene_id", "online_native"))
        self.native_min_keyframes = int(rospy.get_param("~conceptgraph_native_min_keyframes", 6))
        self.native_run_every_keyframes = int(rospy.get_param("~conceptgraph_native_run_every_keyframes", 4))
        self.native_max_keyframes = int(rospy.get_param("~conceptgraph_native_max_keyframes", 80))
        self.native_keyframes: List[SemanticKeyframe] = []
        self.native_runner_busy = False
        self.native_run_seq = 0
        self.native_last_run_keyframe_id = -1
        self.native_last_rgb_stamp: Optional[float] = None
        self.native_last_result: Dict[str, object] = {}
        self.native_last_detection_payload: Optional[Dict[str, object]] = None
        self.native_runner = NativeConceptGraphBatchRunner(
            NativeConceptGraphConfig(
                conceptgraph_root=Path(
                    rospy.get_param("~conceptgraph_native_root", str(EXTERNAL_DEPS_ROOT / "conceptgraph"))
                ),
                env_files=[Path(rospy.get_param("~env_file", str(EXTERNAL_DEPS_ROOT / "conceptgraph" / "env_vars.semantic_lio.bash")))],
                conceptgraph_env=str(rospy.get_param("~conceptgraph_native_env", "conceptgraph")),
                mamba_root_prefix=Path(
                    rospy.get_param("~conceptgraph_native_mamba_root_prefix", str(EXTERNAL_DEPS_ROOT / "micromamba-root"))
                ),
                class_set=str(rospy.get_param("~conceptgraph_native_class_set", "ram")),
                save_suffix=str(rospy.get_param("~conceptgraph_native_save_suffix", "semantic_lio_native")),
                stride=int(rospy.get_param("~conceptgraph_native_stride", 1)),
                mask_conf_threshold=float(rospy.get_param("~conceptgraph_native_mask_conf_threshold", 0.20)),
                timeout_sec=float(rospy.get_param("~conceptgraph_native_timeout_sec", 1200.0)),
                precompute_detections_with_service=parse_bool(
                    rospy.get_param("~conceptgraph_native_precompute_detections_with_service", True)
                ),
                detection_service_url=str(
                    rospy.get_param("~conceptgraph_native_detection_service_url", "http://127.0.0.1:8765")
                ),
                detection_service_timeout_sec=float(
                    rospy.get_param("~conceptgraph_native_detection_service_timeout_sec", 120.0)
                ),
                detection_service_box_threshold=float(
                    rospy.get_param("~conceptgraph_native_detection_service_box_threshold", 0.50)
                ),
                detection_service_text_threshold=float(
                    rospy.get_param("~conceptgraph_native_detection_service_text_threshold", 0.25)
                ),
                detection_service_nms_threshold=float(
                    rospy.get_param("~conceptgraph_native_detection_service_nms_threshold", 0.50)
                ),
                detection_service_min_confidence=float(
                    rospy.get_param("~conceptgraph_native_detection_service_min_confidence", self.bbox_min_confidence)
                ),
                detection_service_classes=tuple(parse_classes(self.perception_classes)),
                build_scenegraph=parse_bool(rospy.get_param("~conceptgraph_native_build_scenegraph", True)),
                scenegraph_async=parse_bool(rospy.get_param("~conceptgraph_native_scenegraph_async", True)),
                scenegraph_timeout_sec=float(rospy.get_param("~conceptgraph_native_scenegraph_timeout_sec", 1800.0)),
                scenegraph_min_views_per_object=int(rospy.get_param("~conceptgraph_native_scenegraph_min_views_per_object", 1)),
                scenegraph_masking_option=str(rospy.get_param("~conceptgraph_native_scenegraph_masking_option", "red_outline")),
            )
        )
        self._reset_native_bbox_cache()

        self.native_live_perception_backend: Optional[GroundedSAMServiceBackend] = None
        self.native_live_perception_backend_error = ""
        if self.native_live_detection_enabled:
            try:
                self.native_live_perception_backend = GroundedSAMServiceBackend(
                    service_url=str(rospy.get_param("~grounded_sam_service_url", "http://127.0.0.1:8765")),
                    classes=parse_classes(self.perception_classes),
                    box_threshold=float(rospy.get_param("~grounded_sam_box_threshold", 0.50)),
                    text_threshold=float(rospy.get_param("~grounded_sam_text_threshold", 0.25)),
                    nms_threshold=float(rospy.get_param("~grounded_sam_nms_threshold", 0.50)),
                    timeout_sec=float(rospy.get_param("~grounded_sam_service_timeout_sec", 120.0)),
                    image_dir=str(
                        rospy.get_param(
                            "~grounded_sam_service_image_dir",
                            "/tmp/semantic_lio_grounded_sam_requests",
                        )
                    ),
                    mask_dir=str(
                        rospy.get_param(
                            "~grounded_sam_service_mask_dir",
                            "/tmp/semantic_lio_grounded_sam_masks",
                        )
                    ),
                    enable_sam=parse_bool(rospy.get_param("~grounded_sam_enable_sam", True)),
                )
            except Exception as exc:
                self.native_live_perception_backend = None
                self.native_live_perception_backend_error = str(exc)
        self.store = SceneGraphStore(self.store_root)

        self.lock = threading.RLock()
        self.rgb_msg: Optional[Image] = None
        self.depth_msg: Optional[Image] = None
        self.camera_info_msg: Optional[CameraInfo] = None
        self.odom_msg: Optional[Odometry] = None
        self.busy = False
        self.update_seq = 0
        self.last_segmentation_wall_time = 0.0 if self.segmentation_first_frame else time.monotonic()
        self.last_status: Dict[str, object] = {
            "state": "starting",
            "scene_graph_store_root": str(self.store_root),
            "perception_backend": self.perception_backend_name,
            "objects_written": 0,
        }

        self.status_pub = rospy.Publisher(
            "/semantic_lio_fusion/online_semantic_observer/status", String, queue_size=1, latch=True
        )
        self.detections_pub = rospy.Publisher(
            "/semantic_lio_fusion/online_semantic_observer/detections", String, queue_size=1
        )

        rospy.Subscriber(self.rgb_topic, Image, self._on_rgb, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, self._on_depth, queue_size=1)
        rospy.Subscriber(self.camera_info_topic, CameraInfo, self._on_camera_info, queue_size=1)
        rospy.Subscriber(self.odom_topic, Odometry, self._on_odom, queue_size=5)
        rospy.Timer(rospy.Duration(max(self.interval_sec, 0.2)), self._timer)
        rospy.Timer(rospy.Duration(1.0), self._publish_status_timer)

        rospy.loginfo(
            "online_semantic_observer started: rgb=%s depth=%s odom=%s store=%s backend=%s live_detection=%s",
            self.rgb_topic,
            self.depth_topic,
            self.odom_topic,
            self.store_root,
            self.perception_backend_name,
            self.native_live_detection_backend_name if self.native_live_detection_enabled else "disabled",
        )

    def _on_rgb(self, msg: Image) -> None:
        with self.lock:
            self.rgb_msg = msg

    def _on_depth(self, msg: Image) -> None:
        with self.lock:
            self.depth_msg = msg

    def _on_camera_info(self, msg: CameraInfo) -> None:
        with self.lock:
            self.camera_info_msg = msg

    def _on_odom(self, msg: Odometry) -> None:
        with self.lock:
            self.odom_msg = msg

    def _publish_status_timer(self, _event) -> None:
        self.status_pub.publish(String(data=json.dumps(self.last_status, ensure_ascii=False, sort_keys=True)))

    def _timer(self, _event) -> None:
        if self.busy:
            return
        thread = threading.Thread(target=self.observe_once, daemon=True)
        thread.start()

    def observe_once(self) -> None:
        self.busy = True
        try:
            self._observe_once_inner()
        except Exception as exc:
            rospy.logwarn("online semantic observation failed: %s", exc)
            self.last_status = {
                "state": "error",
                "error": str(exc),
                "scene_graph_store_root": str(self.store_root),
                "perception_backend": self.perception_backend_name,
                "time": time.time(),
            }
            write_jsonl(self.log_dir / "events.jsonl", self.last_status)
        finally:
            self.busy = False
            if self.run_once:
                rospy.signal_shutdown("online_semantic_observer run_once complete")

    def _observe_once_inner(self) -> None:
        with self.lock:
            rgb_msg = self.rgb_msg
            depth_msg = self.depth_msg
            camera_info_msg = self.camera_info_msg
            odom_msg = self.odom_msg

        missing = [
            name
            for name, msg in [
                ("rgb", rgb_msg),
                ("depth", depth_msg),
                ("odom", odom_msg),
            ]
            if msg is None
        ]
        if missing:
            self.last_status = {
                "state": "waiting_for_topics",
                "missing": missing,
                "perception_backend": self.perception_backend_name,
                "time": time.time(),
            }
            return
        assert rgb_msg is not None and depth_msg is not None and odom_msg is not None
        self._observe_native_conceptgraph(rgb_msg, depth_msg, camera_info_msg, odom_msg)

    def _observe_native_conceptgraph(
        self,
        rgb_msg: Image,
        depth_msg: Image,
        camera_info_msg: Optional[CameraInfo],
        odom_msg: Odometry,
    ) -> None:
        stamp = float(rgb_msg.header.stamp.to_sec())
        if self.native_last_rgb_stamp is not None and stamp <= self.native_last_rgb_stamp:
            self._set_native_collecting_status("conceptgraph_native_waiting_for_new_frame")
            return

        rgb = image_msg_to_rgb_array(rgb_msg)
        if rgb is None:
            self.last_status = {
                "state": "unsupported_rgb_encoding",
                "encoding": rgb_msg.encoding,
                "perception_backend": self.perception_backend_name,
                "time": time.time(),
            }
            return
        depth_m = depth_msg_to_meters(depth_msg)
        if depth_m.size == 0:
            self.last_status = {
                "state": "unsupported_depth_encoding",
                "encoding": depth_msg.encoding,
                "perception_backend": self.perception_backend_name,
                "time": time.time(),
            }
            return

        keyframe = self._write_native_keyframe(rgb, depth_m, rgb_msg, camera_info_msg, odom_msg)
        with self.lock:
            self.native_keyframes.append(keyframe)
            if len(self.native_keyframes) > self.native_max_keyframes:
                self.native_keyframes = self.native_keyframes[-self.native_max_keyframes :]
            self.native_last_rgb_stamp = stamp
            keyframe_count = len(self.native_keyframes)
            latest_keyframe_id = int(self.native_keyframes[-1].keyframe_id)
            keyframes_snapshot = list(self.native_keyframes)

        save_keyframes_json(keyframes_snapshot, self.native_workspace_root / "keyframes" / "keyframes.json")
        live_payload = self._native_live_detection_payload(
            rgb=rgb,
            rgb_msg=rgb_msg,
            depth_m=depth_m,
            camera_info_msg=camera_info_msg,
            odom_msg=odom_msg,
        )
        if live_payload is not None:
            payload = live_payload
            with self.lock:
                self.native_last_detection_payload = dict(payload)
        else:
            payload = self._native_gsa_detection_payload(keyframes_snapshot, self.native_last_result)
            if payload is not None:
                with self.lock:
                    self.native_last_detection_payload = dict(payload)
            else:
                with self.lock:
                    self.native_last_detection_payload = None
                payload = {
                    "stamp": stamp,
                    "image_size": [int(rgb_msg.width), int(rgb_msg.height)],
                    "perception_backend": self.perception_backend_name,
                    "native_conceptgraph": True,
                    "bbox_source": "conceptgraph_gsa",
                    "bbox_overlay_only": True,
                    "keyframes_cached": keyframe_count,
                    "min_keyframes": self.native_min_keyframes,
                    "run_every_keyframes": self.native_run_every_keyframes,
                    "runner_busy": self.native_runner_busy,
                    "last_result": self.native_last_result,
                    "detections": [],
                    "observations": [],
                }
        payload["keyframes_cached"] = keyframe_count
        payload["runner_busy"] = self.native_runner_busy
        if self.native_last_live_status:
            payload["live_detection_status"] = dict(self.native_last_live_status)
        self.detections_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        write_jsonl(self.log_dir / "detections.jsonl", payload)

        should_run = (
            keyframe_count >= self.native_min_keyframes
            and (latest_keyframe_id - self.native_last_run_keyframe_id) >= self.native_run_every_keyframes
            and not self.native_runner_busy
        )
        if should_run:
            self._start_native_conceptgraph_run(keyframes_snapshot)
            self._set_native_collecting_status("conceptgraph_native_running", keyframe_count=keyframe_count)
            return
        self._set_native_collecting_status(keyframe_count=keyframe_count)

    def _native_live_detection_payload(
        self,
        rgb: np.ndarray,
        rgb_msg: Image,
        depth_m: np.ndarray,
        camera_info_msg: Optional[CameraInfo],
        odom_msg: Odometry,
    ) -> Optional[Dict[str, object]]:
        if not self.native_live_detection_enabled:
            self.native_last_live_status = {"state": "disabled"}
            return None
        backend = self.native_live_perception_backend
        if backend is None:
            self.native_last_live_status = {
                "state": "backend_unavailable",
                "backend": self.native_live_detection_backend_name,
                "reason": self.native_live_perception_backend_error,
                "gpu_resident": False,
                "time": time.time(),
            }
            return None
        backend_available, backend_reason = backend.is_available()
        if not backend_available:
            self.native_last_live_status = {
                "state": "backend_unavailable",
                "backend": self.native_live_detection_backend_name,
                "reason": backend_reason,
                "gpu_resident": False,
                "time": time.time(),
            }
            return None

        segmentation_requested = self._segmentation_requested()
        if hasattr(backend, "set_enable_sam"):
            try:
                backend.set_enable_sam(segmentation_requested)
            except Exception:
                pass

        inference_start = time.monotonic()
        try:
            detections = backend.detect(rgb)
        except BackendUnavailable as exc:
            self.native_last_live_status = {
                "state": "backend_unavailable",
                "backend": self.native_live_detection_backend_name,
                "reason": str(exc),
                "gpu_resident": False,
                "time": time.time(),
            }
            return None
        except Exception as exc:
            self.native_last_live_status = {
                "state": "error",
                "backend": self.native_live_detection_backend_name,
                "reason": str(exc),
                "gpu_resident": True,
                "time": time.time(),
            }
            rospy.logwarn("native live detection failed: %s", exc)
            return None

        detections = [item for item in detections if not is_excluded_label(item.label)]
        inference_sec = time.monotonic() - inference_start
        mask_count = sum(1 for item in detections if item.mask is not None)
        if mask_count:
            self.last_segmentation_wall_time = time.monotonic()
        intrinsics = intrinsics_from_camera_info_or_fallback(camera_info_msg, rgb_msg, self.fallback_horizontal_fov)
        observations = [
            obs
            for detection in detections
            if detection.confidence >= self.min_confidence
            for obs in [self._project_detection(detection, depth_m, intrinsics, rgb.shape, odom_msg)]
            if obs is not None
        ]

        saved_version = ""
        object_count = 0
        if observations:
            saved_version, object_count = self._update_scene_graph(observations)

        self.native_last_live_status = {
            "state": "live_updated" if observations else "live_no_projected_objects",
            "backend": self.native_live_detection_backend_name,
            "gpu_resident": True,
            "detections": len(detections),
            "projected_objects": len(observations),
            "segmentation_requested": segmentation_requested,
            "segmentation_mask_count": mask_count,
            "inference_sec": inference_sec,
            "scene_graph_version": saved_version,
            "objects_written": object_count,
            "time": time.time(),
        }
        return {
            "stamp": rgb_msg.header.stamp.to_sec(),
            "image_size": [int(rgb_msg.width), int(rgb_msg.height)],
            "rgb_path": live_detection_image_path(detections),
            "display_rgb_path": live_detection_image_path(detections),
            "perception_backend": self.perception_backend_name,
            "native_conceptgraph": True,
            "bbox_source": self.native_live_detection_backend_name,
            "bbox_overlay_only": True,
            "live_detection": True,
            "live_detection_backend": self.native_live_detection_backend_name,
            "gpu_resident": True,
            "bbox_coordinate_space": "pixel",
            "segmentation_requested": segmentation_requested,
            "segmentation_mask_count": mask_count,
            "bbox_min_confidence": float(self.bbox_min_confidence),
            "inference_sec": inference_sec,
            "scene_graph_version": saved_version,
            "objects_written": object_count,
            "detections": [detection_to_dict(item) for item in detections],
            "observations": [observation_to_dict(item) for item in observations],
        }

    def _write_native_keyframe(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        rgb_msg: Image,
        camera_info_msg: Optional[CameraInfo],
        odom_msg: Odometry,
    ) -> SemanticKeyframe:
        keyframe_id = int(self.native_keyframes[-1].keyframe_id + 1) if self.native_keyframes else 0
        stamp = float(rgb_msg.header.stamp.to_sec())
        stem = "%06d" % keyframe_id
        rgb_dir = self.native_workspace_root / "keyframes" / "rgb"
        depth_dir = self.native_workspace_root / "keyframes" / "depth"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        rgb_path = rgb_dir / (stem + ".png")
        depth_path = depth_dir / (stem + ".npy")
        PILImage.fromarray(np.asarray(rgb, dtype=np.uint8)).save(str(rgb_path))
        np.save(str(depth_path), np.asarray(depth_m, dtype=np.float32))
        fx, fy, cx, cy = intrinsics_from_camera_info_or_fallback(
            camera_info_msg, rgb_msg, self.fallback_horizontal_fov
        )
        intrinsics = CameraIntrinsics(
            width=int(rgb_msg.width),
            height=int(rgb_msg.height),
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
            depth_scale=1.0,
        )
        return SemanticKeyframe(
            keyframe_id=keyframe_id,
            stamp=stamp,
            camera_frame=self.camera_frame,
            rgb_path=rgb_path,
            depth_path=depth_path,
            intrinsics=intrinsics,
            T_map_camera=self._camera_optical_to_map_transform(odom_msg, stamp),
            source_lio_keyframe_id=None,
        )

    def _camera_optical_to_map_transform(self, odom_msg: Odometry, stamp: float) -> Transform3D:
        pose = odom_msg.pose.pose
        q = pose.orientation
        _roll, _pitch, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
        c = math.cos(yaw)
        s = math.sin(yaw)
        r_map_base = np.array(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        # Camera optical coordinates are x-right, y-down, z-forward; base is
        # x-forward, y-left, z-up. This matches _camera_optical_points_to_map.
        r_base_camera = np.array(
            [
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=float,
        )
        t_map_base = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=float)
        t_map_camera = t_map_base + r_map_base @ np.asarray(self.camera_offset_xyz, dtype=float)
        matrix = np.eye(4, dtype=float)
        matrix[:3, :3] = r_map_base @ r_base_camera
        matrix[:3, 3] = t_map_camera
        return Transform3D(
            target_frame=self.map_frame,
            source_frame=self.camera_frame,
            matrix=matrix,
            stamp=stamp,
        )

    def _start_native_conceptgraph_run(self, keyframes: Sequence[SemanticKeyframe]) -> None:
        with self.lock:
            if self.native_runner_busy:
                return
            self.native_runner_busy = True
            self.native_run_seq += 1
            run_seq = self.native_run_seq
            self.native_last_run_keyframe_id = int(keyframes[-1].keyframe_id) if keyframes else self.native_last_run_keyframe_id

        def worker() -> None:
            result = self.native_runner.run_and_import(
                keyframes=keyframes,
                workspace_root=self.native_workspace_root,
                store_root=self.store_root,
                scene_id=self.native_scene_id,
                graph_id=self.graph_id,
                semantic_update_seq=run_seq,
            )
            result_payload = result.to_dict()
            status = {
                "state": result.state,
                "perception_backend": self.perception_backend_name,
                "native_conceptgraph": True,
                "keyframes_cached": len(keyframes),
                "keyframes_used": len(keyframes),
                "source_keyframe_first_id": result.source_keyframe_first_id,
                "source_keyframe_last_id": result.source_keyframe_last_id,
                "source_keyframe_count": result.source_keyframe_count,
                "objects_written": result.object_count,
                "scene_graph_version": result.version_id,
                "conceptgraph_ok": result.ok,
                "conceptgraph_log": str(result.log_path),
                "conceptgraph_pkl": str(result.pkl_path) if result.pkl_path else "",
                "conceptgraph_duration_sec": result.duration_sec,
                "conceptgraph_returncode": result.returncode,
                "scenegraph_ok": result.scenegraph_ok,
                "scenegraph_json_path": str(result.scenegraph_json_path) if result.scenegraph_json_path else "",
                "scenegraph_edges_path": str(result.scenegraph_edges_path) if result.scenegraph_edges_path else "",
                "scenegraph_relations_path": str(result.scenegraph_relations_path) if result.scenegraph_relations_path else "",
                "scenegraph_log_path": str(result.scenegraph_log_path) if result.scenegraph_log_path else "",
                "scenegraph_error": result.scenegraph_error,
                "error": result.error,
                "time": time.time(),
                "last_result": result_payload,
            }
            with self.lock:
                self.native_last_result = result_payload
                self.native_runner_busy = False
                self.last_status = status
            detection_payload = self._native_gsa_detection_payload(keyframes, result_payload)
            if detection_payload is not None:
                with self.lock:
                    self.native_last_detection_payload = dict(detection_payload)
                self.detections_pub.publish(String(data=json.dumps(detection_payload, ensure_ascii=False)))
                write_jsonl(self.log_dir / "detections.jsonl", detection_payload)
            write_jsonl(self.log_dir / "events.jsonl", status)

        threading.Thread(target=worker, daemon=True).start()

    def _reset_native_bbox_cache(self) -> None:
        """Drop stale native bbox files that can collide with new keyframe ids."""

        paths = [self.native_workspace_root / "keyframes"]
        record3d_scene = self.native_workspace_root / "record3d_dataset" / self.native_scene_id
        if record3d_scene.exists():
            paths.extend(record3d_scene.glob("gsa_detections_*"))
        for path in paths:
            try:
                if path.is_dir():
                    shutil.rmtree(str(path))
                elif path.exists():
                    path.unlink()
            except Exception as exc:
                rospy.logwarn("failed to clear stale native bbox cache %s: %s", path, exc)

    def _native_gsa_detection_payload(
        self,
        keyframes: Sequence[SemanticKeyframe],
        result_payload: Dict[str, object],
    ) -> Optional[Dict[str, object]]:
        if not keyframes:
            return None
        output_idx = len(keyframes) - 1
        keyframe = keyframes[min(max(output_idx, 0), len(keyframes) - 1)]
        expected_last_keyframe_id = result_payload.get("source_keyframe_last_id")
        if expected_last_keyframe_id is not None:
            try:
                if int(expected_last_keyframe_id) != int(keyframe.keyframe_id):
                    return None
            except (TypeError, ValueError):
                return None
        detection_dir = (
            self.native_workspace_root
            / "record3d_dataset"
            / self.native_scene_id
            / ("gsa_detections_%s" % self.native_runner.config.class_set)
        )
        detection_path = detection_dir / ("%06d.pkl.gz" % output_idx)
        if not detection_path.exists():
            return None
        try:
            with gzip.open(str(detection_path), "rb") as handle:
                gobs = pickle.load(handle)
        except Exception as exc:
            rospy.logwarn("failed to load ConceptGraph GSA detections for RGB boxes: %s", exc)
            return None

        detections = native_gsa_detections_to_dicts(
            gobs,
            min_confidence=float(self.bbox_min_confidence),
        )
        if not detections:
            return None
        return {
            "stamp": float(keyframe.stamp),
            "image_size": [int(keyframe.intrinsics.width), int(keyframe.intrinsics.height)],
            "rgb_path": str(keyframe.rgb_path),
            "display_rgb_path": str(keyframe.rgb_path),
            "perception_backend": self.perception_backend_name,
            "native_conceptgraph": True,
            "bbox_source": "conceptgraph_gsa",
            "bbox_overlay_only": True,
            "segmentation_requested": False,
            "segmentation_mask_count": 0,
            "bbox_min_confidence": float(self.bbox_min_confidence),
            "keyframe_index": int(output_idx),
            "source_keyframe_id": int(keyframe.keyframe_id),
            "detections_path": str(detection_path),
            "last_result": result_payload,
            "detections": detections,
            "observations": [],
        }

    def _set_native_collecting_status(
        self,
        state: Optional[str] = None,
        keyframe_count: Optional[int] = None,
    ) -> None:
        with self.lock:
            keyframe_count = len(self.native_keyframes) if keyframe_count is None else keyframe_count
            busy = self.native_runner_busy
            last_run_keyframe_id = self.native_last_run_keyframe_id
            latest_keyframe_id = int(self.native_keyframes[-1].keyframe_id) if self.native_keyframes else -1
            last_result = dict(self.native_last_result)
            live_status = dict(self.native_last_live_status)
        if state is None:
            if busy:
                state = "conceptgraph_native_running"
            elif keyframe_count < self.native_min_keyframes:
                state = "conceptgraph_native_collecting"
            elif last_result:
                state = str(last_result.get("state") or "conceptgraph_native_ready")
            else:
                state = "conceptgraph_native_ready"
        remaining = max(0, self.native_min_keyframes - keyframe_count)
        next_run_in = max(0, self.native_run_every_keyframes - (latest_keyframe_id - last_run_keyframe_id))
        self.last_status = {
            "state": state,
            "perception_backend": self.perception_backend_name,
            "native_conceptgraph": True,
            "keyframes_cached": keyframe_count,
            "latest_keyframe_id": latest_keyframe_id,
            "last_run_keyframe_id": last_run_keyframe_id,
            "min_keyframes": self.native_min_keyframes,
            "need_more_keyframes": remaining,
            "next_run_in_keyframes": 0 if keyframe_count < self.native_min_keyframes else next_run_in,
            "runner_busy": busy,
            "objects_written": (
                last_result.get("object_count", 0)
                if last_result
                else live_status.get("objects_written", 0)
            ),
            "scene_graph_version": (
                last_result.get("version_id", "")
                if last_result
                else live_status.get("scene_graph_version", "")
            ),
            "conceptgraph_ok": last_result.get("ok", False) if last_result else False,
            "conceptgraph_log": last_result.get("log_path", "") if last_result else "",
            "conceptgraph_pkl": last_result.get("pkl_path", "") if last_result else "",
            "conceptgraph_duration_sec": last_result.get("duration_sec", 0.0) if last_result else 0.0,
            "scenegraph_ok": last_result.get("scenegraph_ok", False) if last_result else False,
            "scenegraph_json_path": last_result.get("scenegraph_json_path", "") if last_result else "",
            "scenegraph_edges_path": last_result.get("scenegraph_edges_path", "") if last_result else "",
            "scenegraph_relations_path": last_result.get("scenegraph_relations_path", "") if last_result else "",
            "scenegraph_log_path": last_result.get("scenegraph_log_path", "") if last_result else "",
            "scenegraph_error": last_result.get("scenegraph_error", "") if last_result else "",
            "live_detection_enabled": self.native_live_detection_enabled,
            "live_detection_backend": self.native_live_detection_backend_name,
            "live_detection_status": live_status,
            "last_result": last_result,
            "time": time.time(),
        }
        write_jsonl(self.log_dir / "events.jsonl", self.last_status)

    def _segmentation_requested(self) -> bool:
        if self.force_segmentation_every_frame:
            return True
        if self.segmentation_interval_sec <= 0:
            return False
        now = time.monotonic()
        return (now - self.last_segmentation_wall_time) >= self.segmentation_interval_sec

    def _project_detection(
        self,
        detection: Detection2D,
        depth_m: np.ndarray,
        intrinsics: Tuple[float, float, float, float],
        rgb_shape: Tuple[int, ...],
        odom_msg: Odometry,
    ) -> Optional[Observation3D]:
        height_rgb, width_rgb = int(rgb_shape[0]), int(rgb_shape[1])
        height_d, width_d = depth_m.shape[:2]
        bbox_rgb = detection.bbox or mask_bbox(detection.mask) or default_center_bbox(width_rgb, height_rgb)
        bbox_d = scale_and_clip_bbox(bbox_rgb, width_rgb, height_rgb, width_d, height_d)
        if bbox_d is None:
            return None

        x1, y1, x2, y2 = bbox_d
        region = depth_m[y1:y2, x1:x2]
        valid = np.isfinite(region) & (region >= self.depth_min_m) & (region <= self.depth_max_m)
        if detection.mask is not None:
            mask_d = resize_bool_mask(detection.mask, width_d, height_d)
            valid &= mask_d[y1:y2, x1:x2]
        if not np.any(valid):
            return None
        depth_value = float(np.nanmedian(region[valid]))
        fx, fy, cx, cy = intrinsics
        valid_rows, valid_cols = np.nonzero(valid)
        u_all = (x1 + valid_cols).astype(np.float64)
        v_all = (y1 + valid_rows).astype(np.float64)
        z_all = region[valid].astype(np.float64)
        points_camera = np.column_stack(
            [
                (u_all - cx) * z_all / max(fx, 1e-6),
                (v_all - cy) * z_all / max(fy, 1e-6),
                z_all,
            ]
        )
        cloud = self._camera_optical_points_to_map(points_camera, odom_msg)
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        if cloud.shape[0] == 0:
            return None
        cloud = downsample_points(cloud, self.max_object_points)
        point_map = np.median(cloud, axis=0)
        bbox_map = BBox3D.from_points(cloud)
        return Observation3D(
            detection=detection,
            centroid_map=tuple(float(v) for v in point_map),
            pointcloud=cloud,
            bbox_map=bbox_map,
            depth_m=depth_value,
        )

    def _camera_optical_point_to_map(self, point_camera: np.ndarray, odom_msg: Odometry) -> np.ndarray:
        # Gazebo camera image uses optical coordinates: x right, y down, z forward.
        # The simulated base frame uses x forward, y left, z up.
        point_base = np.array(
            [
                point_camera[2],
                -point_camera[0],
                -point_camera[1],
            ],
            dtype=float,
        )
        point_base += np.asarray(self.camera_offset_xyz, dtype=float)

        pose = odom_msg.pose.pose
        q = pose.orientation
        _roll, _pitch, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
        c = math.cos(yaw)
        s = math.sin(yaw)
        x = pose.position.x + c * point_base[0] - s * point_base[1]
        y = pose.position.y + s * point_base[0] + c * point_base[1]
        z = pose.position.z + point_base[2]
        return np.array([x, y, z], dtype=float)

    def _camera_optical_points_to_map(self, points_camera: np.ndarray, odom_msg: Odometry) -> np.ndarray:
        points = np.asarray(points_camera, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            return np.zeros((0, 3), dtype=float)
        point_base = np.column_stack([points[:, 2], -points[:, 0], -points[:, 1]])
        point_base += np.asarray(self.camera_offset_xyz, dtype=float).reshape(1, 3)

        pose = odom_msg.pose.pose
        q = pose.orientation
        _roll, _pitch, yaw = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
        c = math.cos(yaw)
        s = math.sin(yaw)
        out = np.empty_like(point_base)
        out[:, 0] = pose.position.x + c * point_base[:, 0] - s * point_base[:, 1]
        out[:, 1] = pose.position.y + s * point_base[:, 0] + c * point_base[:, 1]
        out[:, 2] = pose.position.z + point_base[:, 2]
        return out

    def _update_scene_graph(self, observations: Sequence[Observation3D]) -> Tuple[str, int]:
        try:
            previous = self.store.load()
            objects = list(previous.objects)
            relations = list(previous.relations)
            fragments = list(previous.fragments)
            keyframes = list(previous.keyframes)
            graph_id = previous.version.graph_id or self.graph_id
            lio_seq = previous.version.lio_pose_graph_seq
            semantic_seq = previous.version.semantic_update_seq + 1
        except Exception:
            objects = []
            relations = []
            fragments = []
            keyframes = []
            graph_id = self.graph_id
            lio_seq = 0
            semantic_seq = 1

        now = time.time()
        for obs in observations:
            objects = self._merge_or_add_object(objects, obs, now)

        version = SceneGraphVersion(
            graph_id=graph_id,
            lio_pose_graph_seq=lio_seq,
            semantic_update_seq=semantic_seq,
            loop_corrected=False,
            created_at=now,
            object_count=len(objects),
            relation_count=len(relations),
        )
        graph = SceneGraph(version=version, objects=objects, relations=relations, fragments=fragments, keyframes=keyframes)
        self.store.save(graph, activate=True)
        return SceneGraphStore.version_id(version), len(objects)

    def _merge_or_add_object(
        self,
        objects: Sequence[ObjectNode],
        obs: Observation3D,
        now: float,
    ) -> List[ObjectNode]:
        label = obs.detection.label
        centroid = np.asarray(obs.centroid_map, dtype=float)
        best_idx = None
        best_dist = float("inf")
        for idx, obj in enumerate(objects):
            if object_label(obj) != label:
                continue
            dist = float(np.linalg.norm(np.asarray(obj.centroid_map[:2]) - centroid[:2]))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx

        updated = list(objects)
        if best_idx is not None and best_dist <= self.merge_distance_m:
            obj = updated[best_idx]
            observations = max(1, int(obj.quality.num_observations))
            new_centroid = (np.asarray(obj.centroid_map, dtype=float) * observations + centroid) / (observations + 1)
            merged_cloud = self._merge_object_cloud(obj, obs.pointcloud)
            cloud_path = self._write_object_cloud(obj.object_id, merged_cloud)
            bbox_map = BBox3D.from_points(merged_cloud) if merged_cloud.size else obs.bbox_map
            updated[best_idx] = ObjectNode(
                object_id=obj.object_id,
                status="active",
                caption=obj.caption or obs.detection.caption,
                centroid_map=tuple(float(v) for v in new_centroid),
                bbox_map=bbox_map,
                pointcloud_map_path=cloud_path,
                fragment_ids=list(obj.fragment_ids),
                support_keyframe_ids=list(obj.support_keyframe_ids),
                class_candidates=[ClassCandidate(label, max(obs.detection.confidence, best_class_confidence(obj)))],
                clip_feature=obj.clip_feature,
                first_seen=obj.first_seen or now,
                last_seen=now,
                dynamic_score=obj.dynamic_score,
                quality=ObjectQuality(
                    num_points=int(merged_cloud.shape[0]),
                    num_observations=observations + 1,
                    mean_mask_confidence=(obj.quality.mean_mask_confidence * observations + obs.detection.confidence)
                    / (observations + 1),
                    association_confidence=max(obj.quality.association_confidence, obs.detection.confidence),
                ),
            )
            return updated

        object_id = "online_obj_%05d" % next_object_index(objects)
        cloud_path = self._write_object_cloud(object_id, obs.pointcloud)
        updated.append(
            ObjectNode(
                object_id=object_id,
                status="active",
                caption=obs.detection.caption or label,
                centroid_map=obs.centroid_map,
                bbox_map=obs.bbox_map,
                pointcloud_map_path=cloud_path,
                class_candidates=[ClassCandidate(label, obs.detection.confidence)],
                clip_feature=FeatureRef(path=None, dim=None, model="online_%s_rgbd" % self.perception_backend_name),
                first_seen=now,
                last_seen=now,
                quality=ObjectQuality(
                    num_points=int(obs.pointcloud.shape[0]),
                    num_observations=1,
                    mean_mask_confidence=obs.detection.confidence,
                    association_confidence=obs.detection.confidence,
                ),
            )
        )
        return updated

    def _merge_object_cloud(self, obj: ObjectNode, new_points: np.ndarray) -> np.ndarray:
        points = np.asarray(new_points, dtype=np.float32)
        try:
            old = np.load(str(obj.pointcloud_map_path)).astype(np.float32)
            if old.ndim == 2 and old.shape[1] == 3:
                points = np.vstack([old, points])
        except Exception:
            pass
        return downsample_points(points, self.max_object_points).astype(np.float32)

    def _write_object_cloud(self, object_id: str, points: np.ndarray) -> Path:
        path = self.object_cloud_dir / ("%s.npy" % object_id)
        np.save(str(path), np.asarray(points, dtype=np.float32))
        return path


def scale_and_clip_bbox(
    bbox: Tuple[float, float, float, float],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bbox
    if 0.0 <= x1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= y2 <= 1.0:
        x1, x2 = x1 * src_w, x2 * src_w
        y1, y2 = y1 * src_h, y2 * src_h
    elif looks_like_1000_grid_bbox((x1, y1, x2, y2), src_w, src_h):
        x1, x2 = x1 * src_w / 1000.0, x2 * src_w / 1000.0
        y1, y2 = y1 * src_h / 1000.0, y2 * src_h / 1000.0
    sx = dst_w / max(float(src_w), 1.0)
    sy = dst_h / max(float(src_h), 1.0)
    px1 = int(max(0, min(dst_w - 1, math.floor(x1 * sx))))
    py1 = int(max(0, min(dst_h - 1, math.floor(y1 * sy))))
    px2 = int(max(px1 + 1, min(dst_w, math.ceil(x2 * sx))))
    py2 = int(max(py1 + 1, min(dst_h, math.ceil(y2 * sy))))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def looks_like_1000_grid_bbox(bbox: Tuple[float, float, float, float], src_w: int, src_h: int) -> bool:
    x1, y1, x2, y2 = bbox
    values = (x1, y1, x2, y2)
    if any(v < 0.0 or v > 1000.0 for v in values):
        return False
    if x2 <= src_w and y2 <= src_h:
        return False
    return x2 > 1.5 * max(float(src_w), 1.0) or y2 > 1.5 * max(float(src_h), 1.0)


def default_center_bbox(width: int, height: int) -> Tuple[float, float, float, float]:
    return width * 0.35, height * 0.35, width * 0.65, height * 0.65


def mask_bbox(mask: Optional[np.ndarray]) -> Optional[Tuple[float, float, float, float]]:
    if mask is None:
        return None
    mask_arr = np.asarray(mask).astype(bool)
    if mask_arr.ndim != 2 or not np.any(mask_arr):
        return None
    ys, xs = np.nonzero(mask_arr)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def resize_bool_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    mask_arr = np.asarray(mask).astype(bool)
    if mask_arr.shape[:2] == (height, width):
        return mask_arr
    try:
        from PIL import Image as PILImage

        pil = PILImage.fromarray(mask_arr.astype(np.uint8) * 255)
        resized = pil.resize((int(width), int(height)), resample=PILImage.NEAREST)
        return np.asarray(resized) > 0
    except Exception:
        ys = np.linspace(0, mask_arr.shape[0] - 1, int(height)).round().astype(int)
        xs = np.linspace(0, mask_arr.shape[1] - 1, int(width)).round().astype(int)
        return mask_arr[np.ix_(ys, xs)]


def depth_msg_to_meters(msg: Image) -> np.ndarray:
    height = int(msg.height)
    width = int(msg.width)
    encoding = str(msg.encoding)
    if height <= 0 or width <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    if encoding in {"32FC1", "32fc1"}:
        return image_buffer_to_array(msg, np.float32, 1).astype(np.float32)
    if encoding in {"16UC1", "mono16"}:
        return image_buffer_to_array(msg, np.uint16, 1).astype(np.float32) * 0.001
    if encoding in {"8UC1", "mono8"}:
        return image_buffer_to_array(msg, np.uint8, 1).astype(np.float32)
    raw = np.frombuffer(msg.data, dtype=np.float32)
    if raw.size >= height * width:
        return raw[: height * width].reshape((height, width)).astype(np.float32)
    raise ValueError("Unsupported depth encoding: %s" % encoding)


def image_buffer_to_array(msg: Image, dtype, channels: int) -> np.ndarray:
    height = int(msg.height)
    width = int(msg.width)
    itemsize = np.dtype(dtype).itemsize
    row_bytes = width * channels * itemsize
    step = int(msg.step) if int(msg.step) > 0 else row_bytes
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    expected = height * step
    if raw.size < expected:
        raise ValueError("Image buffer is shorter than expected")
    rows = raw[:expected].reshape((height, step))[:, :row_bytes]
    arr = rows.reshape((height, width, channels, itemsize)).copy().view(dtype).reshape((height, width, channels))
    if channels == 1:
        return arr[:, :, 0]
    return arr


def intrinsics_from_camera_info_or_fallback(
    msg: Optional[CameraInfo],
    image_msg: Image,
    horizontal_fov: float,
) -> Tuple[float, float, float, float]:
    if msg is not None and msg.K[0] > 0.0 and msg.K[4] > 0.0:
        return float(msg.K[0]), float(msg.K[4]), float(msg.K[2]), float(msg.K[5])
    width = float(image_msg.width)
    height = float(image_msg.height)
    fx = width / (2.0 * math.tan(horizontal_fov / 2.0))
    fy = fx
    return fx, fy, (width - 1.0) / 2.0, (height - 1.0) / 2.0


def downsample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        return np.zeros((0, 3), dtype=np.float32)
    pts = pts[np.isfinite(pts).all(axis=1)]
    max_points = int(max_points)
    if max_points <= 0 or pts.shape[0] <= max_points:
        return pts
    indices = np.linspace(0, pts.shape[0] - 1, max_points).round().astype(np.int64)
    return pts[indices]


def object_label(obj: ObjectNode) -> str:
    if obj.class_candidates:
        return normalize_label(obj.class_candidates[0].name)
    return normalize_label(obj.caption)


def best_class_confidence(obj: ObjectNode) -> float:
    if not obj.class_candidates:
        return 0.0
    return max(float(item.confidence) for item in obj.class_candidates)


def next_object_index(objects: Sequence[ObjectNode]) -> int:
    max_idx = -1
    for obj in objects:
        if obj.object_id.startswith("online_obj_"):
            try:
                max_idx = max(max_idx, int(obj.object_id.rsplit("_", 1)[1]))
            except ValueError:
                pass
    return max_idx + 1


def detection_to_dict(item: Detection2D) -> Dict[str, object]:
    mask_area = int(np.count_nonzero(item.mask)) if item.mask is not None else None
    return {
        "label": item.label,
        "confidence": item.confidence,
        "bbox": list(item.bbox) if item.bbox else None,
        "caption": item.caption,
        "source": item.source,
        "mask_area": mask_area,
        "metadata": item.metadata,
    }


def live_detection_image_path(detections: Sequence[Detection2D]) -> str:
    for item in detections:
        metadata = item.metadata if isinstance(item.metadata, dict) else {}
        path = str(metadata.get("image_path") or "").strip()
        if path:
            return path
    return ""


def native_gsa_detections_to_dicts(gobs: object, min_confidence: float = 0.20) -> List[Dict[str, object]]:
    if not isinstance(gobs, dict):
        return []
    boxes = np.asarray(gobs.get("xyxy", []), dtype=float)
    confidences = np.asarray(gobs.get("confidence", []), dtype=float)
    class_ids = np.asarray(gobs.get("class_id", []), dtype=int)
    classes = gobs.get("classes", [])
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        return []
    out: List[Dict[str, object]] = []
    for idx, box in enumerate(boxes):
        confidence = float(confidences[idx]) if idx < len(confidences) else 0.0
        if confidence < float(min_confidence):
            continue
        class_id = int(class_ids[idx]) if idx < len(class_ids) else -1
        label = "object"
        if isinstance(classes, (list, tuple)) and 0 <= class_id < len(classes):
            label = normalize_label(str(classes[class_id]))
        if not label or is_excluded_label(label):
            continue
        out.append(
            {
                "label": label,
                "confidence": confidence,
                "bbox": [float(value) for value in box.tolist()],
                "caption": label,
                "source": "conceptgraph_gsa",
                "metadata": {"class_id": class_id},
            }
        )
    return out


def observation_to_dict(item: Observation3D) -> Dict[str, object]:
    return {
        "label": item.detection.label,
        "confidence": item.detection.confidence,
        "centroid_map": list(item.centroid_map),
        "depth_m": item.depth_m,
        "num_points": int(item.pointcloud.shape[0]),
        "bbox_map": item.bbox_map.to_dict(),
    }


def write_jsonl(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def main() -> None:
    rospy.init_node("online_semantic_observer", anonymous=False)
    observer = OnlineSemanticObserver()
    if observer.run_once:
        rospy.sleep(1.0)
        observer.observe_once()
    else:
        rospy.spin()


if __name__ == "__main__":
    main()
