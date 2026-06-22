from __future__ import annotations

import base64
import json
import importlib.util
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INDOOR_CLASSES = (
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
)
EXCLUDED_CLASSES = {"door"}


class BackendUnavailable(RuntimeError):
    pass


@dataclass
class Detection2D:
    label: str
    confidence: float
    bbox: Optional[Tuple[float, float, float, float]]
    caption: str = ""
    mask: Optional[np.ndarray] = None
    source: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)


class PerceptionBackend:
    name = "base"

    def is_available(self) -> Tuple[bool, str]:
        return True, "ready"

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        raise NotImplementedError


class GroundedSAMBackend(PerceptionBackend):
    name = "grounded_sam"

    def __init__(
        self,
        gsa_path: Path,
        classes: Sequence[str] = DEFAULT_INDOOR_CLASSES,
        box_threshold: float = 0.50,
        text_threshold: float = 0.25,
        nms_threshold: float = 0.50,
        dino_device: str = "cuda",
        sam_device: str = "cuda",
        enable_sam: bool = True,
    ) -> None:
        self.gsa_path = Path(gsa_path)
        self.classes = tuple(normalize_label(item) for item in classes if normalize_label(item) and not is_excluded_label(item))
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.nms_threshold = float(nms_threshold)
        self.dino_device = dino_device
        self.sam_device = sam_device
        self.enable_sam = bool(enable_sam)
        self._grounding_model = None
        self._sam_predictor = None
        self._torch = None
        self._torchvision = None

    def is_available(self) -> Tuple[bool, str]:
        required = [
            self.gsa_path / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py",
            self.gsa_path / "groundingdino_swint_ogc.pth",
        ]
        if self.enable_sam:
            required.append(self.gsa_path / "sam_vit_h_4b8939.pth")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            return False, "missing Grounded-SAM assets: " + ", ".join(missing)
        self._ensure_python_path()
        for module_name in ("torch", "torchvision", "groundingdino.util.inference"):
            if importlib.util.find_spec(module_name) is None:
                return False, "missing Python module for Grounded-SAM: %s" % module_name
        if self.enable_sam and importlib.util.find_spec("segment_anything") is None:
            return False, "missing Python module for SAM: segment_anything"
        return True, "ready"

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        available, reason = self.is_available()
        if not available:
            raise BackendUnavailable(reason)
        self._load_models()
        assert self._grounding_model is not None

        image_rgb = np.asarray(rgb[:, :, :3], dtype=np.uint8)
        image_bgr = image_rgb[:, :, ::-1].copy()
        detections = self._grounding_model.predict_with_classes(
            image=image_bgr,
            classes=list(self.classes),
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
        )
        xyxy = np.asarray(getattr(detections, "xyxy", np.zeros((0, 4))), dtype=np.float32)
        confidence = np.asarray(getattr(detections, "confidence", np.zeros((0,))), dtype=np.float32)
        class_id = np.asarray(getattr(detections, "class_id", np.zeros((0,), dtype=np.int64)), dtype=np.int64)
        if xyxy.size == 0:
            return []

        keep = np.arange(len(xyxy))
        if self._torch is not None and self._torchvision is not None and len(xyxy) > 0:
            keep = (
                self._torchvision.ops.nms(
                    self._torch.from_numpy(xyxy),
                    self._torch.from_numpy(confidence),
                    self.nms_threshold,
                )
                .cpu()
                .numpy()
            )
        xyxy = xyxy[keep]
        confidence = confidence[keep]
        class_id = class_id[keep]
        valid = class_id >= 0
        xyxy = xyxy[valid]
        confidence = confidence[valid]
        class_id = class_id[valid]

        masks: List[Optional[np.ndarray]] = [None] * len(xyxy)
        if self.enable_sam and self._sam_predictor is not None and len(xyxy) > 0:
            self._sam_predictor.set_image(image_rgb)
            masks = []
            for box in xyxy:
                mask_set, scores, _ = self._sam_predictor.predict(box=box, multimask_output=True)
                best = int(np.argmax(scores)) if len(scores) else 0
                masks.append(np.asarray(mask_set[best], dtype=bool))

        rows: List[Detection2D] = []
        for idx, (box, score, cid) in enumerate(zip(xyxy, confidence, class_id)):
            label = self.classes[int(cid)] if int(cid) < len(self.classes) else "object"
            if is_excluded_label(label):
                continue
            bbox = normalize_bbox_to_image_pixels(tuple(float(v) for v in box), image_rgb.shape[1], image_rgb.shape[0], "pixel")
            rows.append(
                Detection2D(
                    label=label,
                    confidence=clamp01(float(score)),
                    bbox=bbox,
                    caption=label,
                    mask=masks[idx] if idx < len(masks) else None,
                    source=self.name,
                    metadata={"class_id": int(cid)},
                )
            )
        return rows

    def set_enable_sam(self, enabled: bool) -> None:
        self.enable_sam = bool(enabled)

    def warmup(self) -> None:
        available, reason = self.is_available()
        if not available:
            raise BackendUnavailable(reason)
        self._load_models()

    def _load_models(self) -> None:
        self._ensure_python_path()
        if self._torch is None or self._torchvision is None:
            import torch
            import torchvision

            self._torch = torch
            self._torchvision = torchvision
        assert self._torch is not None
        if self._grounding_model is None:
            from groundingdino.util.inference import Model

            dino_device = self.dino_device if self._torch.cuda.is_available() or self.dino_device == "cpu" else "cpu"
            self._grounding_model = Model(
                model_config_path=str(
                    self.gsa_path / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
                ),
                model_checkpoint_path=str(self.gsa_path / "groundingdino_swint_ogc.pth"),
                device=dino_device,
            )
        if not self.enable_sam or self._sam_predictor is not None:
            return
        from segment_anything import SamPredictor, sam_model_registry

        sam_device = self.sam_device if self._torch.cuda.is_available() and self.sam_device == "cuda" else "cpu"
        sam = sam_model_registry["vit_h"](checkpoint=str(self.gsa_path / "sam_vit_h_4b8939.pth"))
        sam.to(device=sam_device)
        self._sam_predictor = SamPredictor(sam)

    def _ensure_python_path(self) -> None:
        for path in (self.gsa_path, self.gsa_path / "GroundingDINO"):
            value = str(path)
            if value not in sys.path:
                sys.path.insert(0, value)


class GroundedSAMServiceBackend(PerceptionBackend):
    name = "grounded_sam"

    def __init__(
        self,
        service_url: str = "http://127.0.0.1:8765",
        classes: Sequence[str] = DEFAULT_INDOOR_CLASSES,
        box_threshold: float = 0.50,
        text_threshold: float = 0.25,
        nms_threshold: float = 0.50,
        timeout_sec: float = 120.0,
        image_dir: str = "/tmp/semantic_lio_grounded_sam_requests",
        mask_dir: str = "/tmp/semantic_lio_grounded_sam_masks",
        enable_sam: bool = True,
    ) -> None:
        self.service_url = service_url.rstrip("/")
        self.classes = tuple(normalize_label(item) for item in classes if normalize_label(item) and not is_excluded_label(item))
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.nms_threshold = float(nms_threshold)
        self.timeout_sec = float(timeout_sec)
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.enable_sam = bool(enable_sam)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.mask_dir.mkdir(parents=True, exist_ok=True)

    def is_available(self) -> Tuple[bool, str]:
        try:
            data = request_json(self.service_url + "/health", timeout_sec=min(self.timeout_sec, 3.0))
        except Exception as exc:
            return False, "Grounded-SAM service is unavailable at %s: %s" % (self.service_url, exc)
        if not bool(data.get("ok", False)):
            return False, str(data.get("reason") or "Grounded-SAM service is not ready")
        return True, str(data.get("status") or "ready")

    def detect(self, rgb: np.ndarray) -> List[Detection2D]:
        available, reason = self.is_available()
        if not available:
            raise BackendUnavailable(reason)

        request_id = "%d_%s" % (int(time.time() * 1000), uuid.uuid4().hex[:8])
        image_path = self.image_dir / ("%s.png" % request_id)
        save_rgb_png(rgb, image_path)
        payload = {
            "image_path": str(image_path),
            "mask_dir": str(self.mask_dir),
            "request_id": request_id,
            "classes": list(self.classes),
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "nms_threshold": self.nms_threshold,
            "enable_sam": self.enable_sam,
        }
        data = request_json(
            self.service_url + "/detect",
            payload=payload,
            timeout_sec=self.timeout_sec,
        )
        detections = data.get("detections", [])
        if not isinstance(detections, list):
            raise BackendUnavailable("Grounded-SAM service returned invalid detections payload")
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        rows: List[Detection2D] = []
        for item in detections:
            if not isinstance(item, dict):
                continue
            label = normalize_label(str(item.get("label") or "object"))
            if is_excluded_label(label):
                continue
            bbox = normalize_bbox_to_image_pixels(
                parse_bbox(item.get("bbox")),
                width=width,
                height=height,
                coordinate_space="pixel",
            )
            mask = load_mask_from_payload(item)
            try:
                confidence = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            rows.append(
                Detection2D(
                    label=label,
                    confidence=clamp01(confidence),
                    bbox=bbox,
                    caption=str(item.get("caption") or label),
                    mask=mask,
                    source=self.name,
                    metadata={
                        "service_url": self.service_url,
                        "image_path": str(image_path),
                        "mask_path": item.get("mask_path"),
                        "request_id": request_id,
                    },
                )
            )
        return rows

    def set_enable_sam(self, enabled: bool) -> None:
        self.enable_sam = bool(enabled)


def parse_classes(value: object) -> Tuple[str, ...]:
    if value is None:
        return DEFAULT_INDOOR_CLASSES
    if isinstance(value, str):
        rows = [item.strip() for item in value.replace(";", ",").split(",")]
    elif isinstance(value, Iterable):
        rows = [str(item).strip() for item in value]
    else:
        rows = []
    parsed = tuple(normalize_label(item) for item in rows if normalize_label(item) and not is_excluded_label(item))
    return parsed or DEFAULT_INDOOR_CLASSES


def parse_bbox(value: object) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in value]
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def normalize_bbox_to_image_pixels(
    bbox: Optional[Tuple[float, float, float, float]],
    width: int,
    height: int,
    coordinate_space: str = "auto",
) -> Optional[Tuple[float, float, float, float]]:
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    mode = (coordinate_space or "auto").strip().lower()
    values = (x1, y1, x2, y2)
    if mode in {"normalized", "norm", "0-1"} or all(0.0 <= value <= 1.0 for value in values):
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    elif mode in {"1000", "0-1000"}:
        x1, x2 = x1 * width / 1000.0, x2 * width / 1000.0
        y1, y2 = y1 * height / 1000.0, y2 * height / 1000.0
    elif mode not in {"auto", "pixel", "pixels", "image"}:
        raise ValueError("unknown bbox coordinate space: %s" % coordinate_space)

    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(x1 + 1.0, min(float(width), x2))
    y2 = max(y1 + 1.0, min(float(height), y2))
    return x1, y1, x2, y2


def normalize_label(label: str) -> str:
    label = label.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "door": "door",
        "doors": "door",
        "doorway": "door",
        "entryway": "door",
        "门": "door",
        "门口": "door",
        "房门": "door",
        "coffee_maker": "coffee_maker",
        "coffee_machine": "coffee_maker",
        "trash_can": "trash_can",
        "garbage_bin": "trash_can",
        "display": "monitor",
        "screen": "monitor",
        "tv": "monitor",
    }
    return aliases.get(label, label)


def is_excluded_label(label: object) -> bool:
    text = str(label or "").strip().lower()
    normalized = normalize_label(text)
    tokens = {token for token in normalized.split("_") if token}
    return (
        normalized in EXCLUDED_CLASSES
        or bool(tokens & EXCLUDED_CLASSES)
        or "门" in text
        or normalized in {"doors", "doorway", "entryway"}
    )


def save_rgb_png(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    array = np.asarray(array[:, :, :3], dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(path)


def request_json(url: str, payload: Optional[Dict[str, object]] = None, timeout_sec: float = 30.0) -> Dict[str, object]:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError("HTTP %s: %s" % (exc.code, body[:500])) from exc
    data_obj = json.loads(body)
    if not isinstance(data_obj, dict):
        raise RuntimeError("response must be a JSON object")
    return data_obj


def load_mask_from_payload(item: Dict[str, object]) -> Optional[np.ndarray]:
    mask_path = item.get("mask_path")
    if mask_path:
        try:
            return np.load(str(mask_path)).astype(bool)
        except Exception:
            return None
    mask_b64 = item.get("mask_npy_base64")
    if isinstance(mask_b64, str) and mask_b64:
        try:
            raw = base64.b64decode(mask_b64)
            with tempfile.NamedTemporaryFile(suffix=".npy") as handle:
                handle.write(raw)
                handle.flush()
                return np.load(handle.name).astype(bool)
        except Exception:
            return None
    return None


def clamp01(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
