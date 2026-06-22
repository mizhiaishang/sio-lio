from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from semantic_lio_fusion.geometry.transforms import Transform3D


def _path_to_str(value: Optional[Path]) -> Optional[str]:
    return None if value is None else str(value)


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 1.0

    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=float,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CameraIntrinsics":
        return cls(**data)


@dataclass(frozen=True)
class FrameQuality:
    depth_valid_ratio: float = 1.0
    blur_score: Optional[float] = None
    exposure_score: Optional[float] = None
    sync_dt_ms: Optional[float] = None
    accepted: bool = True
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameQuality":
        return cls(**data)


@dataclass(frozen=True)
class FeatureRef:
    path: Optional[Path] = None
    dim: Optional[int] = None
    model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"path": _path_to_str(self.path), "dim": self.dim, "model": self.model}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureRef":
        path = data.get("path")
        return cls(path=Path(path) if path else None, dim=data.get("dim"), model=data.get("model", ""))


@dataclass(frozen=True)
class ClassCandidate:
    name: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClassCandidate":
        return cls(**data)


@dataclass(frozen=True)
class BBox3D:
    center: Sequence[float]
    size: Sequence[float]
    yaw: float = 0.0

    def __post_init__(self) -> None:
        center = tuple(float(v) for v in self.center)
        size = tuple(float(v) for v in self.size)
        if len(center) != 3 or len(size) != 3:
            raise ValueError("BBox3D center and size must contain 3 values")
        if any(v < 0.0 for v in size):
            raise ValueError("BBox3D size values must be non-negative")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "size", size)

    @classmethod
    def from_points(cls, points_xyz: Any) -> "BBox3D":
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points_xyz must have shape (N, 3)")
        if points.shape[0] == 0:
            return cls(center=(0.0, 0.0, 0.0), size=(0.0, 0.0, 0.0))
        p_min = points.min(axis=0)
        p_max = points.max(axis=0)
        return cls(center=tuple((p_min + p_max) / 2.0), size=tuple(p_max - p_min))

    def distance_to(self, other: "BBox3D") -> float:
        return float(np.linalg.norm(np.asarray(self.center) - np.asarray(other.center)))

    def to_dict(self) -> Dict[str, Any]:
        return {"center": list(self.center), "size": list(self.size), "yaw": self.yaw}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BBox3D":
        return cls(center=data["center"], size=data["size"], yaw=data.get("yaw", 0.0))


@dataclass(frozen=True)
class ObjectQuality:
    num_points: int = 0
    num_observations: int = 0
    mean_mask_confidence: float = 0.0
    association_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectQuality":
        return cls(**data)


@dataclass(frozen=True)
class SemanticKeyframe:
    keyframe_id: int
    stamp: float
    camera_frame: str
    rgb_path: Path
    depth_path: Path
    intrinsics: CameraIntrinsics
    T_map_camera: Transform3D
    source_lio_keyframe_id: Optional[int] = None
    quality: FrameQuality = field(default_factory=FrameQuality)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "keyframe_id": self.keyframe_id,
            "stamp": self.stamp,
            "camera_frame": self.camera_frame,
            "rgb_path": str(self.rgb_path),
            "depth_path": str(self.depth_path),
            "intrinsics": self.intrinsics.to_dict(),
            "T_map_camera": self.T_map_camera.to_dict(),
            "source_lio_keyframe_id": self.source_lio_keyframe_id,
            "quality": self.quality.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticKeyframe":
        return cls(
            keyframe_id=data["keyframe_id"],
            stamp=data["stamp"],
            camera_frame=data["camera_frame"],
            rgb_path=Path(data["rgb_path"]),
            depth_path=Path(data["depth_path"]),
            intrinsics=CameraIntrinsics.from_dict(data["intrinsics"]),
            T_map_camera=Transform3D.from_dict(data["T_map_camera"]),
            source_lio_keyframe_id=data.get("source_lio_keyframe_id"),
            quality=FrameQuality.from_dict(data.get("quality", {})),
        )


@dataclass(frozen=True)
class ObjectFragment3D:
    fragment_id: str
    semantic_keyframe_id: int
    detection_id: str
    points_camera_path: Path
    local_bbox_camera: BBox3D
    mask_area: int = 0
    mask_confidence: float = 0.0
    clip_feature: FeatureRef = field(default_factory=FeatureRef)
    class_candidates: List[ClassCandidate] = field(default_factory=list)
    caption_candidates: List[str] = field(default_factory=list)
    points_map_cache_path: Optional[Path] = None

    def load_camera_points(self) -> np.ndarray:
        return np.load(str(self.points_camera_path))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fragment_id": self.fragment_id,
            "semantic_keyframe_id": self.semantic_keyframe_id,
            "detection_id": self.detection_id,
            "points_camera_path": str(self.points_camera_path),
            "points_map_cache_path": _path_to_str(self.points_map_cache_path),
            "local_bbox_camera": self.local_bbox_camera.to_dict(),
            "mask_area": self.mask_area,
            "mask_confidence": self.mask_confidence,
            "clip_feature": self.clip_feature.to_dict(),
            "class_candidates": [item.to_dict() for item in self.class_candidates],
            "caption_candidates": list(self.caption_candidates),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectFragment3D":
        cache_path = data.get("points_map_cache_path")
        return cls(
            fragment_id=data["fragment_id"],
            semantic_keyframe_id=data["semantic_keyframe_id"],
            detection_id=data["detection_id"],
            points_camera_path=Path(data["points_camera_path"]),
            points_map_cache_path=Path(cache_path) if cache_path else None,
            local_bbox_camera=BBox3D.from_dict(data["local_bbox_camera"]),
            mask_area=data.get("mask_area", 0),
            mask_confidence=data.get("mask_confidence", 0.0),
            clip_feature=FeatureRef.from_dict(data.get("clip_feature", {})),
            class_candidates=[
                ClassCandidate.from_dict(item) for item in data.get("class_candidates", [])
            ],
            caption_candidates=list(data.get("caption_candidates", [])),
        )


@dataclass(frozen=True)
class ObjectNode:
    object_id: str
    status: str
    caption: str
    centroid_map: Sequence[float]
    bbox_map: BBox3D
    pointcloud_map_path: Path
    fragment_ids: List[str] = field(default_factory=list)
    support_keyframe_ids: List[int] = field(default_factory=list)
    class_candidates: List[ClassCandidate] = field(default_factory=list)
    clip_feature: FeatureRef = field(default_factory=FeatureRef)
    first_seen: float = 0.0
    last_seen: float = 0.0
    dynamic_score: float = 0.0
    quality: ObjectQuality = field(default_factory=ObjectQuality)

    def __post_init__(self) -> None:
        centroid = tuple(float(v) for v in self.centroid_map)
        if len(centroid) != 3:
            raise ValueError("ObjectNode centroid_map must contain 3 values")
        object.__setattr__(self, "centroid_map", centroid)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "status": self.status,
            "class_candidates": [item.to_dict() for item in self.class_candidates],
            "caption": self.caption,
            "clip_feature": self.clip_feature.to_dict(),
            "centroid_map": list(self.centroid_map),
            "bbox_map": self.bbox_map.to_dict(),
            "pointcloud_map_path": str(self.pointcloud_map_path),
            "fragment_ids": list(self.fragment_ids),
            "support_keyframe_ids": list(self.support_keyframe_ids),
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "dynamic_score": self.dynamic_score,
            "quality": self.quality.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectNode":
        return cls(
            object_id=data["object_id"],
            status=data.get("status", "active"),
            class_candidates=[
                ClassCandidate.from_dict(item) for item in data.get("class_candidates", [])
            ],
            caption=data.get("caption", ""),
            clip_feature=FeatureRef.from_dict(data.get("clip_feature", {})),
            centroid_map=data["centroid_map"],
            bbox_map=BBox3D.from_dict(data["bbox_map"]),
            pointcloud_map_path=Path(data["pointcloud_map_path"]),
            fragment_ids=list(data.get("fragment_ids", [])),
            support_keyframe_ids=list(data.get("support_keyframe_ids", [])),
            first_seen=data.get("first_seen", 0.0),
            last_seen=data.get("last_seen", 0.0),
            dynamic_score=data.get("dynamic_score", 0.0),
            quality=ObjectQuality.from_dict(data.get("quality", {})),
        )


@dataclass(frozen=True)
class RelationEdge:
    subject_id: str
    predicate: str
    object_id: str
    confidence: float
    source: str
    support_keyframe_ids: List[int] = field(default_factory=list)
    graph_version: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RelationEdge":
        return cls(**data)


@dataclass(frozen=True)
class SceneGraphVersion:
    graph_id: str
    lio_pose_graph_seq: int
    semantic_update_seq: int
    loop_corrected: bool
    created_at: float
    object_count: int
    relation_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneGraphVersion":
        return cls(**data)


@dataclass(frozen=True)
class SceneGraph:
    version: SceneGraphVersion
    objects: List[ObjectNode] = field(default_factory=list)
    relations: List[RelationEdge] = field(default_factory=list)
    fragments: List[ObjectFragment3D] = field(default_factory=list)
    keyframes: List[SemanticKeyframe] = field(default_factory=list)

    def object_by_id(self, object_id: str) -> ObjectNode:
        for item in self.objects:
            if item.object_id == object_id:
                return item
        raise KeyError(object_id)

    def keyframe_by_id(self, keyframe_id: int) -> SemanticKeyframe:
        for item in self.keyframes:
            if item.keyframe_id == keyframe_id:
                return item
        raise KeyError(keyframe_id)

    def fragments_for_object(self, object_id: str) -> List[ObjectFragment3D]:
        obj = self.object_by_id(object_id)
        fragment_ids = set(obj.fragment_ids)
        return [item for item in self.fragments if item.fragment_id in fragment_ids]


@dataclass(frozen=True)
class LioKeyframe:
    keyframe_id: int
    stamp: float
    T_map_lidar: Transform3D
    cloud_path: Optional[Path] = None


@dataclass(frozen=True)
class LioTrajectory:
    keyframes: List[LioKeyframe] = field(default_factory=list)

    def transforms(self) -> Iterable[Transform3D]:
        for keyframe in self.keyframes:
            yield keyframe.T_map_lidar
