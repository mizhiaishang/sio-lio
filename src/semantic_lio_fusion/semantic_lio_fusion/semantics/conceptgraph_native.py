from __future__ import annotations

import json
import gzip
import pickle
from dataclasses import replace
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence
import urllib.request

from semantic_lio_fusion.datasets.conceptgraph_record3d import ConceptGraphRecord3DExporter
from semantic_lio_fusion.domain import ObjectNode, RelationEdge, SceneGraph, SemanticKeyframe
from semantic_lio_fusion.semantics.conceptgraph_importer import ConceptGraphSceneMapImporter
from semantic_lio_fusion.semantics.conceptgraph_runner import (
    DEFAULT_CONCEPTGRAPH_ROOT,
    DEFAULT_MAMBA_ROOT_PREFIX,
    ConceptGraphCommandBuilder,
)
from semantic_lio_fusion.store.scene_graph_store import SceneGraphStore


@dataclass
class NativeConceptGraphConfig:
    """Configuration for running the original ConceptGraph pipeline on cached frames."""

    conceptgraph_root: Path = DEFAULT_CONCEPTGRAPH_ROOT
    env_files: Sequence[Path] = field(
        default_factory=lambda: [
            DEFAULT_CONCEPTGRAPH_ROOT / "env_vars.bash",
            DEFAULT_CONCEPTGRAPH_ROOT / "env_vars.semantic_lio.bash",
        ]
    )
    conceptgraph_env: str = "conceptgraph"
    mamba_root_prefix: Path = DEFAULT_MAMBA_ROOT_PREFIX
    class_set: str = "ram"
    save_suffix: str = "semantic_lio_native"
    stride: int = 1
    mask_conf_threshold: float = 0.20
    timeout_sec: float = 1200.0
    depth_scale: float = 1000.0
    precompute_detections_with_service: bool = True
    detection_service_url: str = "http://127.0.0.1:8765"
    detection_service_timeout_sec: float = 120.0
    detection_service_box_threshold: float = 0.50
    detection_service_text_threshold: float = 0.25
    detection_service_nms_threshold: float = 0.50
    detection_service_min_confidence: float = 0.50
    detection_service_classes: Sequence[str] = field(default_factory=tuple)
    build_scenegraph: bool = True
    scenegraph_async: bool = True
    scenegraph_timeout_sec: float = 1800.0
    scenegraph_min_views_per_object: int = 1
    scenegraph_masking_option: str = "red_outline"


@dataclass
class NativeConceptGraphRunResult:
    ok: bool
    state: str
    dataset_root: Path
    scene_id: str
    dataset_config: Path
    script_path: Path
    log_path: Path
    pkl_path: Optional[Path] = None
    scenegraph_cache_dir: Optional[Path] = None
    scenegraph_json_path: Optional[Path] = None
    scenegraph_edges_path: Optional[Path] = None
    scenegraph_relations_path: Optional[Path] = None
    scenegraph_log_path: Optional[Path] = None
    scenegraph_ok: bool = False
    scenegraph_error: str = ""
    version_id: str = ""
    object_count: int = 0
    returncode: Optional[int] = None
    error: str = ""
    duration_sec: float = 0.0
    source_keyframe_first_id: Optional[int] = None
    source_keyframe_last_id: Optional[int] = None
    source_keyframe_count: int = 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "state": self.state,
            "dataset_root": str(self.dataset_root),
            "scene_id": self.scene_id,
            "dataset_config": str(self.dataset_config),
            "script_path": str(self.script_path),
            "log_path": str(self.log_path),
            "pkl_path": str(self.pkl_path) if self.pkl_path else "",
            "scenegraph_cache_dir": str(self.scenegraph_cache_dir) if self.scenegraph_cache_dir else "",
            "scenegraph_json_path": str(self.scenegraph_json_path) if self.scenegraph_json_path else "",
            "scenegraph_edges_path": str(self.scenegraph_edges_path) if self.scenegraph_edges_path else "",
            "scenegraph_relations_path": str(self.scenegraph_relations_path) if self.scenegraph_relations_path else "",
            "scenegraph_log_path": str(self.scenegraph_log_path) if self.scenegraph_log_path else "",
            "scenegraph_ok": self.scenegraph_ok,
            "scenegraph_error": self.scenegraph_error,
            "version_id": self.version_id,
            "object_count": self.object_count,
            "returncode": self.returncode,
            "error": self.error,
            "duration_sec": self.duration_sec,
            "source_keyframe_first_id": self.source_keyframe_first_id,
            "source_keyframe_last_id": self.source_keyframe_last_id,
            "source_keyframe_count": self.source_keyframe_count,
        }


class NativeConceptGraphBatchRunner:
    """Exports cached keyframes and invokes the original ConceptGraph scripts.

    This is intentionally a batch adapter. The online ROS node can collect RGB-D
    keyframes continuously, while this runner performs the heavy neural
    ConceptGraph work asynchronously and atomically swaps the imported
    SceneGraphStore version after a complete run.
    """

    def __init__(self, config: NativeConceptGraphConfig = NativeConceptGraphConfig()) -> None:
        self.config = config
        self.command_builder = ConceptGraphCommandBuilder(
            conceptgraph_root=config.conceptgraph_root,
            env_files=list(config.env_files),
            conceptgraph_env=config.conceptgraph_env,
            mamba_root_prefix=config.mamba_root_prefix,
        )

    def run_and_import(
        self,
        keyframes: Sequence[SemanticKeyframe],
        workspace_root: Path,
        store_root: Path,
        scene_id: str,
        graph_id: str,
        semantic_update_seq: int = 1,
    ) -> NativeConceptGraphRunResult:
        started = time.monotonic()
        workspace_root = Path(workspace_root)
        dataset_root = workspace_root / "record3d_dataset"
        run_root = workspace_root / "runs" / ("run_%06d" % semantic_update_seq)
        log_path = run_root / "conceptgraph_native.log"
        script_path = run_root / "run_conceptgraph_native.sh"
        scenegraph_log_path = run_root / "conceptgraph_native_scenegraph.log"
        scenegraph_script_path = run_root / "run_conceptgraph_native_scenegraph.sh"
        dataset_config = dataset_root / ("%s_record3d.yaml" % scene_id)
        run_root.mkdir(parents=True, exist_ok=True)
        source_keyframes = list(keyframes)
        first_keyframe_id = int(source_keyframes[0].keyframe_id) if source_keyframes else None
        last_keyframe_id = int(source_keyframes[-1].keyframe_id) if source_keyframes else None
        source_keyframe_count = len(source_keyframes)

        try:
            scene_dir = dataset_root / scene_id
            if scene_dir.exists():
                shutil.rmtree(str(scene_dir))
            ConceptGraphRecord3DExporter(depth_scale=self.config.depth_scale, copy_files=True).export(
                source_keyframes,
                dataset_root,
                scene_id,
            )
            precomputed_detections = False
            if self.config.precompute_detections_with_service:
                precomputed_detections = precompute_conceptgraph_detections_with_service(
                    dataset_root=dataset_root,
                    scene_id=scene_id,
                    class_set=self.config.class_set,
                    classes=self.config.detection_service_classes,
                    service_url=self.config.detection_service_url,
                    timeout_sec=self.config.detection_service_timeout_sec,
                    box_threshold=self.config.detection_service_box_threshold,
                    text_threshold=self.config.detection_service_text_threshold,
                    nms_threshold=self.config.detection_service_nms_threshold,
                    min_confidence=self.config.detection_service_min_confidence,
                )
            script = self.command_builder.script(
                dataset_root,
                dataset_config,
                scene_id,
                stride=self.config.stride,
                class_set=self.config.class_set,
                save_suffix=self.config.save_suffix,
                mask_conf_threshold=self.config.mask_conf_threshold,
                skip_detection=precomputed_detections,
            )
            script_path.write_text(script, encoding="utf-8")
            script_path.chmod(0o755)
            proc = run_script_with_live_log(
                script_path=script_path,
                cwd=run_root,
                log_path=log_path,
                timeout_sec=self.config.timeout_sec,
            )
            if proc.returncode != 0:
                return NativeConceptGraphRunResult(
                    ok=False,
                    state="conceptgraph_native_failed",
                    dataset_root=dataset_root,
                    scene_id=scene_id,
                    dataset_config=dataset_config,
                    script_path=script_path,
                    log_path=log_path,
                    returncode=proc.returncode,
                    error="ConceptGraph command failed; see log",
                    duration_sec=time.monotonic() - started,
                    source_keyframe_first_id=first_keyframe_id,
                    source_keyframe_last_id=last_keyframe_id,
                    source_keyframe_count=source_keyframe_count,
                )

            pkl_path = find_native_conceptgraph_result(
                dataset_root,
                scene_id,
                self.config.class_set,
                self.config.save_suffix,
            )
            if pkl_path is None:
                return NativeConceptGraphRunResult(
                    ok=False,
                    state="conceptgraph_native_missing_output",
                    dataset_root=dataset_root,
                    scene_id=scene_id,
                    dataset_config=dataset_config,
                    script_path=script_path,
                    log_path=log_path,
                    returncode=proc.returncode,
                    error="ConceptGraph did not write a pcd_saves/full_pcd output",
                    duration_sec=time.monotonic() - started,
                    source_keyframe_first_id=first_keyframe_id,
                    source_keyframe_last_id=last_keyframe_id,
                    source_keyframe_count=source_keyframe_count,
                )

            graph = import_native_conceptgraph_pkl(
                pkl_path=pkl_path,
                store_root=Path(store_root),
                graph_id=graph_id,
                semantic_update_seq=semantic_update_seq,
            )
            preserved_existing = int(graph.version.semantic_update_seq) != int(semantic_update_seq)
            scenegraph_result = NativeSceneGraphResult()
            if preserved_existing:
                scenegraph_result = NativeSceneGraphResult(
                    ok=False,
                    cache_dir=run_root / "scenegraph_cache",
                    scenegraph_json_path=run_root / "scenegraph_cache" / "scene_graph.json",
                    edges_path=run_root / "scenegraph_cache" / "cfslam_scenegraph_edges.pkl",
                    relations_path=run_root / "scenegraph_cache" / "cfslam_object_relations.json",
                    log_path=scenegraph_log_path,
                    error="ConceptGraph batch result was empty; preserved the previous non-empty scene graph",
                )
            elif self.config.build_scenegraph and self.config.scenegraph_async:
                scenegraph_result = NativeSceneGraphResult(
                    ok=False,
                    cache_dir=run_root / "scenegraph_cache",
                    scenegraph_json_path=run_root / "scenegraph_cache" / "scene_graph.json",
                    edges_path=run_root / "scenegraph_cache" / "cfslam_scenegraph_edges.pkl",
                    relations_path=run_root / "scenegraph_cache" / "cfslam_object_relations.json",
                    log_path=scenegraph_log_path,
                    error="ConceptGraph scenegraph is running asynchronously; object map is already active",
                )
                self._start_scenegraph_merge_thread(
                    base_graph=graph,
                    store_root=Path(store_root),
                    pkl_path=pkl_path,
                    workspace_root=workspace_root,
                    run_root=run_root,
                    script_path=scenegraph_script_path,
                    log_path=scenegraph_log_path,
                )
            elif self.config.build_scenegraph:
                scenegraph_result = self._run_native_scenegraph(
                    pkl_path=pkl_path,
                    workspace_root=workspace_root,
                    run_root=run_root,
                    script_path=scenegraph_script_path,
                    log_path=scenegraph_log_path,
                )
                if scenegraph_result.ok:
                    graph = merge_native_scenegraph_relations(
                        graph=graph,
                        store_root=Path(store_root),
                        edges_path=scenegraph_result.edges_path,
                        relations_path=scenegraph_result.relations_path,
                    )
            version_id = SceneGraphStore.version_id(graph.version)
            return NativeConceptGraphRunResult(
                ok=True,
                state="conceptgraph_native_preserved_existing" if preserved_existing else "conceptgraph_native_updated",
                dataset_root=dataset_root,
                scene_id=scene_id,
                dataset_config=dataset_config,
                script_path=script_path,
                log_path=log_path,
                pkl_path=pkl_path,
                scenegraph_cache_dir=scenegraph_result.cache_dir,
                scenegraph_json_path=scenegraph_result.scenegraph_json_path,
                scenegraph_edges_path=scenegraph_result.edges_path,
                scenegraph_relations_path=scenegraph_result.relations_path,
                scenegraph_log_path=scenegraph_result.log_path,
                scenegraph_ok=scenegraph_result.ok,
                scenegraph_error=scenegraph_result.error,
                version_id=version_id,
                object_count=len(graph.objects),
                returncode=proc.returncode,
                duration_sec=time.monotonic() - started,
                source_keyframe_first_id=first_keyframe_id,
                source_keyframe_last_id=last_keyframe_id,
                source_keyframe_count=source_keyframe_count,
            )
        except subprocess.TimeoutExpired as exc:
            log_path.write_text(str(exc), encoding="utf-8")
            return NativeConceptGraphRunResult(
                ok=False,
                state="conceptgraph_native_timeout",
                dataset_root=dataset_root,
                scene_id=scene_id,
                dataset_config=dataset_config,
                script_path=script_path,
                log_path=log_path,
                error="ConceptGraph run timed out after %.1fs" % self.config.timeout_sec,
                duration_sec=time.monotonic() - started,
                source_keyframe_first_id=first_keyframe_id,
                source_keyframe_last_id=last_keyframe_id,
                source_keyframe_count=source_keyframe_count,
            )
        except Exception as exc:
            log_path.write_text(str(exc), encoding="utf-8")
            return NativeConceptGraphRunResult(
                ok=False,
                state="conceptgraph_native_error",
                dataset_root=dataset_root,
                scene_id=scene_id,
                dataset_config=dataset_config,
                script_path=script_path,
                log_path=log_path,
                error=str(exc),
                duration_sec=time.monotonic() - started,
                source_keyframe_first_id=first_keyframe_id,
                source_keyframe_last_id=last_keyframe_id,
                source_keyframe_count=source_keyframe_count,
            )

    def _run_native_scenegraph(
        self,
        pkl_path: Path,
        workspace_root: Path,
        run_root: Path,
        script_path: Path,
        log_path: Path,
    ) -> "NativeSceneGraphResult":
        cache_dir = Path(run_root) / "scenegraph_cache"
        script = self.command_builder.scenegraph_script(
            mapfile=Path(pkl_path),
            cache_dir=cache_dir,
            min_views_per_object=self.config.scenegraph_min_views_per_object,
            masking_option=self.config.scenegraph_masking_option,
        )
        script_path.write_text(script, encoding="utf-8")
        script_path.chmod(0o755)
        try:
            proc = run_script_with_live_log(
                script_path=script_path,
                cwd=run_root,
                log_path=log_path,
                timeout_sec=self.config.scenegraph_timeout_sec,
            )
            scenegraph_json = cache_dir / "scene_graph.json"
            edges_path = cache_dir / "cfslam_scenegraph_edges.pkl"
            relations_path = cache_dir / "cfslam_object_relations.json"
            ok = proc.returncode == 0 and scenegraph_json.exists()
            return NativeSceneGraphResult(
                ok=ok,
                cache_dir=cache_dir,
                scenegraph_json_path=scenegraph_json if scenegraph_json.exists() else None,
                edges_path=edges_path if edges_path.exists() else None,
                relations_path=relations_path if relations_path.exists() else None,
                log_path=log_path,
                returncode=proc.returncode,
                error="" if ok else "ConceptGraph scenegraph command failed or scene_graph.json missing",
            )
        except subprocess.TimeoutExpired as exc:
            log_path.write_text(str(exc), encoding="utf-8")
            return NativeSceneGraphResult(
                ok=False,
                cache_dir=cache_dir,
                log_path=log_path,
                error="ConceptGraph scenegraph timed out after %.1fs" % self.config.scenegraph_timeout_sec,
            )
        except Exception as exc:
            log_path.write_text(str(exc), encoding="utf-8")
            return NativeSceneGraphResult(
                ok=False,
                cache_dir=cache_dir,
                log_path=log_path,
                error=str(exc),
            )

    def _start_scenegraph_merge_thread(
        self,
        base_graph: SceneGraph,
        store_root: Path,
        pkl_path: Path,
        workspace_root: Path,
        run_root: Path,
        script_path: Path,
        log_path: Path,
    ) -> None:
        base_version_id = SceneGraphStore.version_id(base_graph.version)

        def worker() -> None:
            result = self._run_native_scenegraph(
                pkl_path=pkl_path,
                workspace_root=workspace_root,
                run_root=run_root,
                script_path=script_path,
                log_path=log_path,
            )
            if not result.ok:
                return
            store = SceneGraphStore(store_root)
            try:
                active_id = store.active_version_id()
            except Exception:
                active_id = ""
            if active_id != base_version_id:
                return
            merge_native_scenegraph_relations(
                graph=base_graph,
                store_root=store_root,
                edges_path=result.edges_path,
                relations_path=result.relations_path,
            )

        threading.Thread(target=worker, daemon=True).start()


@dataclass
class NativeSceneGraphResult:
    ok: bool = False
    cache_dir: Optional[Path] = None
    scenegraph_json_path: Optional[Path] = None
    edges_path: Optional[Path] = None
    relations_path: Optional[Path] = None
    log_path: Optional[Path] = None
    returncode: Optional[int] = None
    error: str = ""


@dataclass
class LoggedProcessResult:
    returncode: int


def run_script_with_live_log(script_path: Path, cwd: Path, log_path: Path, timeout_sec: float) -> LoggedProcessResult:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [str(script_path)],
            cwd=str(cwd),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            returncode = proc.wait(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            raise
    return LoggedProcessResult(returncode=returncode)


def precompute_conceptgraph_detections_with_service(
    dataset_root: Path,
    scene_id: str,
    class_set: str,
    classes: Sequence[str],
    service_url: str,
    timeout_sec: float,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    min_confidence: float,
) -> bool:
    scene_dir = Path(dataset_root) / scene_id
    image_paths = sorted((scene_dir / "rgb").glob("*.png"))
    if not image_paths:
        return False
    service_url = service_url.rstrip("/")
    try:
        health = request_json(service_url + "/health", timeout_sec=min(float(timeout_sec), 5.0))
    except Exception:
        return False
    if not bool(health.get("ok", False)):
        return False

    class_rows = list(classes) if classes else default_service_classes()
    detections_dir = scene_dir / ("gsa_detections_%s" % class_set)
    detections_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        output_path = detections_dir / image_path.with_suffix(".pkl.gz").name
        payload = {
            "image_path": str(image_path),
            "output_path": str(output_path),
            "classes": class_rows,
            "box_threshold": float(box_threshold),
            "text_threshold": float(text_threshold),
            "nms_threshold": float(nms_threshold),
            "min_confidence": float(min_confidence),
        }
        try:
            result = request_json(
                service_url + "/conceptgraph_detections",
                payload=payload,
                timeout_sec=float(timeout_sec),
            )
        except Exception:
            return False
        if not bool(result.get("ok", False)) or not output_path.exists():
            return False

    (scene_dir / ("gsa_classes_%s.json" % class_set)).write_text(
        json.dumps(class_rows, ensure_ascii=False), encoding="utf-8"
    )
    return all_valid_conceptgraph_detection_files(image_paths, detections_dir)


def all_valid_conceptgraph_detection_files(image_paths: Sequence[Path], detections_dir: Path) -> bool:
    for image_path in image_paths:
        output_path = Path(detections_dir) / image_path.with_suffix(".pkl.gz").name
        if not output_path.exists():
            return False
        try:
            with gzip.open(str(output_path), "rb") as handle:
                gobs = pickle.load(handle)
        except Exception:
            return False
        if not isinstance(gobs, dict):
            return False
        for key in ("xyxy", "confidence", "class_id", "mask", "classes", "image_feats", "text_feats"):
            if key not in gobs:
                return False
    return True


def request_json(url: str, payload: Optional[dict] = None, timeout_sec: float = 30.0) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=float(timeout_sec)) as response:
        return json.loads(response.read().decode("utf-8"))


def default_service_classes() -> List[str]:
    return [
        "chair",
        "table",
        "desk",
        "cabinet",
        "refrigerator",
        "microwave",
        "coffee_maker",
        "whiteboard",
        "monitor",
        "plant",
        "sink",
        "printer",
        "trash_can",
        "sofa",
    ]


def import_native_conceptgraph_pkl(
    pkl_path: Path,
    store_root: Path,
    graph_id: str,
    semantic_update_seq: int,
) -> SceneGraph:
    store_root = Path(store_root)
    import_dir = store_root.parent / "conceptgraph_native_import"
    graph = ConceptGraphSceneMapImporter().import_pkl(
        pkl_path=Path(pkl_path),
        output_dir=import_dir,
        graph_id=graph_id,
        lio_pose_graph_seq=0,
        semantic_update_seq=semantic_update_seq,
        class_names=load_native_class_names(Path(pkl_path)),
    )
    store = SceneGraphStore(store_root)
    try:
        active_graph = store.load()
    except Exception:
        active_graph = None
    if active_graph is not None and active_graph.objects:
        graph = merge_scene_graph_objects(active_graph, graph)
    store.save(graph, activate=True)
    return graph


def merge_scene_graph_objects(previous: SceneGraph, current: SceneGraph) -> SceneGraph:
    """Preserve accumulated online semantic objects across native batch imports."""

    merged = list(current.objects)
    for obj in previous.objects:
        match = find_matching_object(obj, merged)
        if match is None:
            if any(item.object_id == obj.object_id for item in merged):
                obj = replace(obj, object_id=unique_object_id(obj.object_id, merged))
            merged.append(obj)
    version = replace(
        current.version,
        object_count=len(merged),
        relation_count=len(current.relations),
    )
    return SceneGraph(
        version=version,
        objects=merged,
        relations=list(current.relations),
        fragments=list(current.fragments),
        keyframes=list(current.keyframes),
    )


def find_matching_object(candidate: ObjectNode, objects: Sequence[ObjectNode]) -> Optional[ObjectNode]:
    candidate_label = normalized_object_label(candidate)
    candidate_xy = object_xy(candidate)
    for obj in objects:
        if obj.object_id == candidate.object_id:
            label_matches = bool(candidate_label and candidate_label == normalized_object_label(obj))
            if label_matches or np_distance(candidate_xy, object_xy(obj)) <= 0.35:
                return obj
            continue
        if candidate_label and candidate_label == normalized_object_label(obj):
            if np_distance(candidate_xy, object_xy(obj)) <= 0.9:
                return obj
    return None


def unique_object_id(base_id: str, objects: Sequence[ObjectNode]) -> str:
    used = {item.object_id for item in objects}
    if base_id not in used:
        return base_id
    idx = 1
    while True:
        candidate = "%s_hist%03d" % (base_id, idx)
        if candidate not in used:
            return candidate
        idx += 1


def normalized_object_label(obj: ObjectNode) -> str:
    if obj.caption:
        return normalize_label_text(obj.caption)
    if obj.class_candidates:
        best = max(obj.class_candidates, key=lambda item: item.confidence)
        return normalize_label_text(best.name)
    return ""


def normalize_label_text(text: str) -> str:
    return "".join(ch for ch in str(text or "").strip().lower().replace(" ", "_") if ch.isalnum() or ch == "_")


def object_xy(obj: ObjectNode) -> tuple:
    return (float(obj.centroid_map[0]), float(obj.centroid_map[1]))


def np_distance(a: tuple, b: tuple) -> float:
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def merge_native_scenegraph_relations(
    graph: SceneGraph,
    store_root: Path,
    edges_path: Optional[Path],
    relations_path: Optional[Path],
) -> SceneGraph:
    relations = load_native_scenegraph_relations(graph, edges_path=edges_path, relations_path=relations_path)
    if not relations:
        return graph
    version = replace(graph.version, relation_count=len(relations))
    updated = SceneGraph(
        version=version,
        objects=list(graph.objects),
        relations=relations,
        fragments=list(graph.fragments),
        keyframes=list(graph.keyframes),
    )
    SceneGraphStore(store_root).save(updated, activate=True)
    return updated


def load_native_scenegraph_relations(
    graph: SceneGraph,
    edges_path: Optional[Path],
    relations_path: Optional[Path],
) -> List[RelationEdge]:
    edges = load_scenegraph_edges(edges_path)
    relation_rows = load_scenegraph_relation_rows(relations_path)
    if not edges:
        return []
    version_id = SceneGraphStore.version_id(graph.version)
    object_ids = {item.object_id for item in graph.objects}
    out: List[RelationEdge] = []
    for idx, edge in enumerate(edges):
        if len(edge) < 3:
            continue
        try:
            subject_idx = int(edge[0])
            object_idx = int(edge[1])
        except (TypeError, ValueError):
            continue
        subject_id = "cg_obj_%05d" % subject_idx
        object_id = "cg_obj_%05d" % object_idx
        if subject_id not in object_ids or object_id not in object_ids:
            continue
        predicate = normalize_native_relation(str(edge[2]))
        if not predicate:
            continue
        relation_row = relation_rows[idx] if idx < len(relation_rows) and isinstance(relation_rows[idx], dict) else {}
        confidence = 0.85 if relation_row else 0.75
        out.append(
            RelationEdge(
                subject_id=subject_id,
                predicate=predicate,
                object_id=object_id,
                confidence=confidence,
                source="conceptgraph_scenegraph",
                support_keyframe_ids=[],
                graph_version=version_id,
            )
        )
    return out


def load_scenegraph_edges(edges_path: Optional[Path]) -> List[tuple]:
    if edges_path is None or not Path(edges_path).exists():
        return []
    try:
        with open(str(edges_path), "rb") as f:
            data = pickle.load(f)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [tuple(item) for item in data if isinstance(item, (list, tuple))]


def load_scenegraph_relation_rows(relations_path: Optional[Path]) -> List[dict]:
    if relations_path is None or not Path(relations_path).exists():
        return []
    try:
        data = json.loads(Path(relations_path).read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def normalize_native_relation(value: str) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    if not text or text in {"none of these", "fail", "invalid"}:
        return ""
    mapping = {
        "a on b": "on",
        "b on a": "supports",
        "a in b": "inside",
        "b in a": "contains",
    }
    return mapping.get(text, text.replace(" ", "_"))


def load_native_class_names(pkl_path: Path) -> Optional[List[str]]:
    scene_dir = Path(pkl_path).parents[1]
    candidates = sorted(scene_dir.glob("gsa_classes_*.json"))
    if not candidates:
        return None
    try:
        data = json.loads(candidates[-1].read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(item) for item in data]
    except Exception:
        return None
    return None


def find_native_conceptgraph_result(
    dataset_root: Path,
    scene_id: str,
    class_set: str,
    save_suffix: str,
) -> Optional[Path]:
    pcd_dir = Path(dataset_root) / scene_id / "pcd_saves"
    base = pcd_dir / ("full_pcd_%s_%s.pkl.gz" % (class_set, save_suffix))
    candidates = [
        Path(str(base)[:-7] + "_post.pkl.gz") if str(base).endswith(".pkl.gz") else base,
        base,
    ]
    candidates.extend(sorted(pcd_dir.glob("full_pcd_*_post.pkl.gz"), reverse=True))
    candidates.extend(sorted(pcd_dir.glob("full_pcd_*.pkl.gz"), reverse=True))
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None
