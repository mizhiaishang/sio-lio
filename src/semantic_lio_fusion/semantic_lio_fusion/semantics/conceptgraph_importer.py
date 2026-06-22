from __future__ import annotations

import gzip
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from semantic_lio_fusion.domain import (
    BBox3D,
    ClassCandidate,
    FeatureRef,
    ObjectNode,
    ObjectQuality,
    SceneGraph,
    SceneGraphVersion,
)

WORKTREE_ROOT = Path(os.environ.get("WORKTREE_ROOT", Path(__file__).resolve().parents[4]))


class ConceptGraphSceneMapImporter:
    """Imports ConceptGraph serialized object maps into SceneGraph objects."""

    def import_pkl(
        self,
        pkl_path: Path,
        output_dir: Path,
        graph_id: str,
        lio_pose_graph_seq: int = 0,
        semantic_update_seq: int = 0,
        class_names: Optional[List[str]] = None,
    ) -> SceneGraph:
        output_dir = Path(output_dir)
        object_cloud_dir = output_dir / "object_clouds"
        feature_dir = output_dir / "features"
        object_cloud_dir.mkdir(parents=True, exist_ok=True)
        feature_dir.mkdir(parents=True, exist_ok=True)

        raw_objects = self._load_raw_objects(pkl_path)
        objects = []
        for idx, raw in enumerate(raw_objects):
            objects.append(
                self._convert_object(
                    idx,
                    raw,
                    object_cloud_dir=object_cloud_dir,
                    feature_dir=feature_dir,
                    class_names=class_names,
                )
            )
        version = SceneGraphVersion(
            graph_id=graph_id,
            lio_pose_graph_seq=lio_pose_graph_seq,
            semantic_update_seq=semantic_update_seq,
            loop_corrected=False,
            created_at=time.time(),
            object_count=len(objects),
            relation_count=0,
        )
        return SceneGraph(version=version, objects=objects)

    def _load_raw_objects(self, pkl_path: Path) -> List[Dict[str, Any]]:
        ensure_conceptgraph_pickle_imports()
        with gzip.open(str(pkl_path), "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "objects" in data:
            return list(data["objects"])
        if isinstance(data, list):
            return list(data)
        raise ValueError("Unsupported ConceptGraph scene map format: %s" % type(data))

    def _convert_object(
        self,
        idx: int,
        raw: Dict[str, Any],
        object_cloud_dir: Path,
        feature_dir: Path,
        class_names: Optional[List[str]],
    ) -> ObjectNode:
        object_id = "cg_obj_%05d" % idx
        points = np.asarray(raw.get("pcd_np", np.zeros((0, 3))), dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            points = np.zeros((0, 3), dtype=float)
        pointcloud_path = object_cloud_dir / ("%s.npy" % object_id)
        np.save(str(pointcloud_path), points)

        bbox_points = np.asarray(raw.get("bbox_np", points), dtype=float)
        if bbox_points.ndim != 2 or bbox_points.shape[1] != 3 or bbox_points.shape[0] == 0:
            bbox = BBox3D.from_points(points)
        else:
            bbox = BBox3D.from_points(bbox_points)

        centroid = tuple(np.mean(points, axis=0)) if points.shape[0] else tuple(bbox.center)
        class_candidates = self._class_candidates(raw.get("class_id", []), class_names, raw.get("class_name", []))
        caption = self._caption(raw, class_candidates)
        clip_feature = self._write_feature(raw.get("clip_ft"), feature_dir, object_id)
        image_ids = raw.get("image_idx", [])
        support_keyframe_ids = sorted(set(int(v) for v in _as_list(image_ids) if _is_intlike(v)))
        num_detections = int(raw.get("num_detections", len(support_keyframe_ids)))
        confidences = _numeric_list(raw.get("conf", []))
        mean_confidence = float(np.mean(confidences)) if confidences else 0.0
        return ObjectNode(
            object_id=object_id,
            status="active",
            caption=caption,
            centroid_map=centroid,
            bbox_map=bbox,
            pointcloud_map_path=pointcloud_path,
            fragment_ids=[],
            support_keyframe_ids=support_keyframe_ids,
            class_candidates=class_candidates,
            clip_feature=clip_feature,
            first_seen=0.0,
            last_seen=0.0,
            dynamic_score=0.0,
            quality=ObjectQuality(
                num_points=int(points.shape[0]),
                num_observations=max(num_detections, len(support_keyframe_ids)),
                mean_mask_confidence=mean_confidence,
                association_confidence=0.0,
            ),
        )

    def _class_candidates(
        self, raw_class_ids: Any, class_names: Optional[List[str]], raw_class_names: Any = None
    ) -> List[ClassCandidate]:
        names = [str(v) for v in _as_list(raw_class_names) if str(v).strip()]
        if names:
            unique_names, counts = np.unique(np.asarray(names, dtype=object), return_counts=True)
            total = float(np.sum(counts))
            return [
                ClassCandidate(name=str(name), confidence=float(count) / total)
                for name, count in sorted(zip(unique_names, counts), key=lambda item: item[1], reverse=True)
            ]

        ids = [int(v) for v in _as_list(raw_class_ids) if _is_intlike(v)]
        if not ids:
            return []
        unique, counts = np.unique(np.asarray(ids), return_counts=True)
        total = float(np.sum(counts))
        candidates = []
        for class_id, count in sorted(zip(unique, counts), key=lambda item: item[1], reverse=True):
            name = "class_%d" % class_id
            if class_names is not None and 0 <= int(class_id) < len(class_names):
                name = class_names[int(class_id)]
            candidates.append(ClassCandidate(name=name, confidence=float(count) / total))
        return candidates

    def _caption(self, raw: Dict[str, Any], candidates: List[ClassCandidate]) -> str:
        if "caption" in raw and raw["caption"]:
            return str(raw["caption"])
        if "caption_dict" in raw and raw["caption_dict"]:
            caption_dict = raw["caption_dict"]
            if isinstance(caption_dict, dict):
                for key in ["summary", "caption", "object_tag"]:
                    if caption_dict.get(key):
                        return str(caption_dict[key])
            return str(caption_dict)
        if candidates:
            return candidates[0].name
        return "object"

    def _write_feature(self, clip_ft: Any, feature_dir: Path, object_id: str) -> FeatureRef:
        if clip_ft is None:
            return FeatureRef()
        feature = np.asarray(clip_ft)
        path = feature_dir / ("%s_clip.npy" % object_id)
        np.save(str(path), feature)
        dim = int(feature.shape[-1]) if feature.ndim > 0 else 1
        return FeatureRef(path=path, dim=dim, model="conceptgraph_native_openclip")


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _numeric_list(value: Any) -> List[float]:
    result = []
    for item in _as_list(value):
        try:
            result.append(float(item))
        except Exception:
            pass
    return result


def _is_intlike(value: Any) -> bool:
    try:
        int(value)
        return True
    except Exception:
        return False


def ensure_conceptgraph_pickle_imports() -> None:
    """Make ConceptGraph pickle-only dependencies visible to the ROS Python process."""

    candidates = []
    explicit = os.environ.get("CONCEPTGRAPH_PYTHON_SITE_PACKAGES", "")
    if explicit:
        candidates.extend(Path(item) for item in explicit.split(os.pathsep) if item)

    for root in [
        os.environ.get("MAMBA_ROOT_PREFIX"),
        str(WORKTREE_ROOT / "deps" / "micromamba-root"),
    ]:
        if not root:
            continue
        env_root = Path(root) / "envs" / os.environ.get("CONCEPTGRAPH_ENV", "conceptgraph")
        candidates.extend(sorted((env_root / "lib").glob("python*/site-packages")))

    for path in candidates:
        text = str(path)
        if path.exists() and text not in sys.path:
            sys.path.append(text)
