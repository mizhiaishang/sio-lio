#!/usr/bin/env python3
"""Create an active empty SceneGraphStore version.

This is used by unknown-environment demos where the semantic map must start
blank. Online perception can later replace this version with incrementally
observed objects.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_lio_fusion.domain import SceneGraph, SceneGraphVersion
from semantic_lio_fusion.store.scene_graph_store import SceneGraphStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-root", required=True, type=Path)
    parser.add_argument("--graph-id", default="unknown_empty_scene")
    parser.add_argument("--lio-pose-graph-seq", default=0, type=int)
    parser.add_argument("--semantic-update-seq", default=0, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    version = SceneGraphVersion(
        graph_id=args.graph_id,
        lio_pose_graph_seq=args.lio_pose_graph_seq,
        semantic_update_seq=args.semantic_update_seq,
        loop_corrected=False,
        created_at=time.time(),
        object_count=0,
        relation_count=0,
    )
    store = SceneGraphStore(args.store_root)
    version_dir = store.save(SceneGraph(version=version), activate=True)
    print("empty_scene_graph: %s" % version_dir)
    print("active_version: %s" % SceneGraphStore.version_id(version))


if __name__ == "__main__":
    main()
