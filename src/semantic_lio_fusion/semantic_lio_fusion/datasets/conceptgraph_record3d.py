from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable, List

import numpy as np
import yaml

from semantic_lio_fusion.domain import CameraIntrinsics, SemanticKeyframe


_RECORD3D_POSE_CONVENTION = np.diag([1.0, -1.0, -1.0, 1.0])


class ConceptGraphRecord3DExporter:
    """Exports SemanticKeyframes as a ConceptGraph-supported record3d dataset."""

    def __init__(self, depth_scale: float = 1000.0, copy_files: bool = True) -> None:
        self.depth_scale = depth_scale
        self.copy_files = copy_files

    def export(
        self,
        keyframes: Iterable[SemanticKeyframe],
        dataset_root: Path,
        scene_id: str,
    ) -> Path:
        keyframe_list = list(keyframes)
        if not keyframe_list:
            raise ValueError("Cannot export an empty keyframe list")

        dataset_root = Path(dataset_root)
        scene_dir = dataset_root / scene_id
        rgb_dir = scene_dir / "rgb"
        depth_dir = scene_dir / "depth"
        poses_dir = scene_dir / "poses"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        poses_dir.mkdir(parents=True, exist_ok=True)

        for output_idx, keyframe in enumerate(keyframe_list):
            stem = "%06d" % output_idx
            self._copy_rgb(keyframe.rgb_path, rgb_dir / (stem + ".png"))
            self._write_depth(keyframe.depth_path, depth_dir / (stem + ".png"))
            np.save(str(poses_dir / (stem + ".npy")), self._pose_for_record3d_loader(keyframe))

        self._write_manifest(scene_dir, scene_id, keyframe_list)
        self._write_dataset_config(dataset_root / (scene_id + "_record3d.yaml"), keyframe_list[0].intrinsics)
        return scene_dir

    def _copy_rgb(self, source: Path, target: Path) -> None:
        source = Path(source)
        if self.copy_files:
            shutil.copyfile(str(source), str(target))
        else:
            if target.exists():
                target.unlink()
            target.symlink_to(source.resolve())

    def _write_depth(self, source: Path, target: Path) -> None:
        source = Path(source)
        if source.suffix.lower() == ".png":
            if self.copy_files:
                shutil.copyfile(str(source), str(target))
            else:
                if target.exists():
                    target.unlink()
                target.symlink_to(source.resolve())
            return

        if source.suffix.lower() != ".npy":
            raise ValueError("Depth must be .png or .npy: %s" % source)

        depth_m = np.load(str(source)).astype(float)
        depth_mm = np.clip(depth_m * self.depth_scale, 0, np.iinfo(np.uint16).max).astype(
            np.uint16
        )
        _write_png_uint16(target, depth_mm)

    def _pose_for_record3d_loader(self, keyframe: SemanticKeyframe) -> np.ndarray:
        # ConceptGraph's Record3DDataset loads pose as P @ c2w @ P.T. Store
        # P @ desired @ P.T so the loaded pose recovers desired T_map_camera.
        return _RECORD3D_POSE_CONVENTION @ keyframe.T_map_camera.matrix @ _RECORD3D_POSE_CONVENTION.T

    def _write_manifest(
        self, scene_dir: Path, scene_id: str, keyframes: List[SemanticKeyframe]
    ) -> None:
        manifest = {
            "scene_id": scene_id,
            "format": "record3d",
            "num_keyframes": len(keyframes),
            "keyframes": [
                {
                    "keyframe_id": item.keyframe_id,
                    "stamp": item.stamp,
                    "source_rgb_path": str(item.rgb_path),
                    "source_depth_path": str(item.depth_path),
                    "T_map_camera": item.T_map_camera.to_dict(),
                }
                for item in keyframes
            ],
        }
        (scene_dir / "semantic_lio_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _write_dataset_config(self, path: Path, intrinsics: CameraIntrinsics) -> None:
        config = {
            "dataset_name": "record3d",
            "camera_params": {
                "image_height": intrinsics.height,
                "image_width": intrinsics.width,
                "fx": float(intrinsics.fx),
                "fy": float(intrinsics.fy),
                "cx": float(intrinsics.cx),
                "cy": float(intrinsics.cy),
                "png_depth_scale": float(self.depth_scale),
            },
        }
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _import_imageio():
    try:
        import imageio.v2 as imageio
    except Exception:
        import imageio
    return imageio


def _write_png_uint16(path: Path, image: np.ndarray) -> None:
    try:
        imageio = _import_imageio()
        imageio.imwrite(str(path), image)
        return
    except ImportError:
        pass

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Writing depth PNG requires imageio or Pillow") from exc
    Image.fromarray(image.astype(np.uint16), mode="I;16").save(str(path))
