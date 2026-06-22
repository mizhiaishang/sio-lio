from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import List, Optional

from semantic_lio_fusion.domain import (
    ObjectFragment3D,
    ObjectNode,
    RelationEdge,
    SceneGraph,
    SceneGraphVersion,
    SemanticKeyframe,
)


class SceneGraphStore:
    """Versioned scene graph store backed by JSON metadata and point files."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.active_file = self.root / "active_version.txt"

    def save(self, scene_graph: SceneGraph, activate: bool = False) -> Path:
        version_dir = self._version_dir(scene_graph.version)
        if version_dir.exists():
            shutil.rmtree(str(version_dir))
        version_dir.mkdir(parents=True)

        self._write_json(version_dir / "metadata.json", scene_graph.version.to_dict())
        self._write_json(version_dir / "objects.json", [item.to_dict() for item in scene_graph.objects])
        self._write_json(
            version_dir / "relations.json", [item.to_dict() for item in scene_graph.relations]
        )
        self._write_json(
            version_dir / "fragments.json", [item.to_dict() for item in scene_graph.fragments]
        )
        self._write_json(
            version_dir / "keyframes.json", [item.to_dict() for item in scene_graph.keyframes]
        )
        if activate:
            self.activate(scene_graph.version)
        return version_dir

    def load(self, version_id: Optional[str] = None) -> SceneGraph:
        if version_id is None:
            version_id = self.active_version_id()
        version_dir = self.root / "versions" / version_id
        if not version_dir.exists():
            raise FileNotFoundError(str(version_dir))

        version = SceneGraphVersion.from_dict(self._read_json(version_dir / "metadata.json"))
        objects = [ObjectNode.from_dict(item) for item in self._read_json(version_dir / "objects.json")]
        relations = [
            RelationEdge.from_dict(item) for item in self._read_json(version_dir / "relations.json")
        ]
        fragments = [
            ObjectFragment3D.from_dict(item) for item in self._read_json(version_dir / "fragments.json")
        ]
        keyframes_path = version_dir / "keyframes.json"
        keyframes: List[SemanticKeyframe] = []
        if keyframes_path.exists():
            keyframes = [SemanticKeyframe.from_dict(item) for item in self._read_json(keyframes_path)]
        return SceneGraph(version=version, objects=objects, relations=relations, fragments=fragments, keyframes=keyframes)

    def activate(self, version: SceneGraphVersion) -> None:
        self.active_file.write_text(self.version_id(version), encoding="utf-8")

    def active_version_id(self) -> str:
        if not self.active_file.exists():
            raise LookupError("No active scene graph version")
        return self.active_file.read_text(encoding="utf-8").strip()

    def list_versions(self) -> List[str]:
        if not self.versions_dir.exists():
            return []
        return sorted(path.name for path in self.versions_dir.iterdir() if path.is_dir())

    def _version_dir(self, version: SceneGraphVersion) -> Path:
        return self.versions_dir / self.version_id(version)

    @staticmethod
    def version_id(version: SceneGraphVersion) -> str:
        return "%s_lio%04d_sem%04d" % (
            version.graph_id,
            version.lio_pose_graph_seq,
            version.semantic_update_seq,
        )

    @staticmethod
    def _write_json(path: Path, data: object) -> None:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _read_json(path: Path) -> object:
        return json.loads(path.read_text(encoding="utf-8"))
