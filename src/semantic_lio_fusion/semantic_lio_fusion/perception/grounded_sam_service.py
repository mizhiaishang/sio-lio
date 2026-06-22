from __future__ import annotations

import argparse
import gzip
import json
import logging
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from semantic_lio_fusion.perception.backends import (
    DEFAULT_INDOOR_CLASSES,
    BackendUnavailable,
    GroundedSAMBackend,
    parse_bool,
    parse_classes,
)


LOG = logging.getLogger("grounded_sam_service")
WORKTREE_ROOT = Path(__file__).resolve().parents[4]


class GroundedSAMService:
    def __init__(
        self,
        gsa_path: Path,
        classes,
        box_threshold: float,
        text_threshold: float,
        nms_threshold: float,
        dino_device: str,
        sam_device: str,
        enable_sam: bool,
        clip_device: str,
        clip_checkpoint: Optional[Path] = None,
    ) -> None:
        self.lock = threading.RLock()
        self.clip_lock = threading.RLock()
        self.clip_device = clip_device
        self.clip_checkpoint = Path(clip_checkpoint) if clip_checkpoint else None
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._clip_ready = False
        self._clip_error = ""
        self.backend = GroundedSAMBackend(
            gsa_path=gsa_path,
            classes=classes,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_threshold=nms_threshold,
            dino_device=dino_device,
            sam_device=sam_device,
            enable_sam=enable_sam,
        )

    def health(self) -> Dict[str, object]:
        ok, reason = self.backend.is_available()
        dino_ready = bool(self.backend._grounding_model is not None)
        sam_ready = bool(not self.backend.enable_sam or self.backend._sam_predictor is not None)
        return {
            "ok": ok,
            "status": "ready" if ok else "unavailable",
            "reason": reason,
            "backend": self.backend.name,
            "gpu_resident": bool(dino_ready and sam_ready and self._clip_ready),
            "dino_ready": dino_ready,
            "sam_ready": sam_ready,
            "clip_ready": bool(self._clip_ready),
            "clip_device": self.clip_device,
            "clip_error": self._clip_error,
        }

    def detect(self, payload: Dict[str, object]) -> Dict[str, object]:
        # GroundingDINO/SAM model objects are not thread-safe. ThreadingHTTPServer
        # still keeps the service responsive for health checks, but inference is
        # serialized to avoid corrupting CUDA state.
        with self.lock:
            image_path = Path(str(payload.get("image_path") or ""))
            if not image_path.exists():
                raise ValueError("image_path does not exist: %s" % image_path)
            classes = parse_classes(payload.get("classes")) if payload.get("classes") else self.backend.classes
            if tuple(classes) != tuple(self.backend.classes):
                self.backend.classes = tuple(classes)
            self.backend.box_threshold = float(payload.get("box_threshold", self.backend.box_threshold))
            self.backend.text_threshold = float(payload.get("text_threshold", self.backend.text_threshold))
            self.backend.nms_threshold = float(payload.get("nms_threshold", self.backend.nms_threshold))
            if "enable_sam" in payload:
                self.backend.set_enable_sam(parse_bool(payload.get("enable_sam")))

            rgb = load_rgb_image(image_path)
            detections = self.backend.detect(rgb)
            mask_dir = Path(str(payload.get("mask_dir") or "/tmp/semantic_lio_grounded_sam_masks"))
            request_id = safe_name(str(payload.get("request_id") or image_path.stem))
            mask_dir.mkdir(parents=True, exist_ok=True)

            rows: List[Dict[str, object]] = []
            for idx, det in enumerate(detections):
                mask_path: Optional[Path] = None
                mask_area = None
                if det.mask is not None:
                    mask = np.asarray(det.mask).astype(bool)
                    mask_area = int(np.count_nonzero(mask))
                    mask_path = mask_dir / ("%s_%03d_%s.npy" % (request_id, idx, safe_name(det.label)))
                    np.save(str(mask_path), mask)
                rows.append(
                    {
                        "label": det.label,
                        "confidence": float(det.confidence),
                        "bbox": list(det.bbox) if det.bbox else None,
                        "caption": det.caption,
                        "source": det.source,
                        "mask_path": str(mask_path) if mask_path else None,
                        "mask_area": mask_area,
                        "metadata": det.metadata,
                    }
                )
            return {
                "ok": True,
                "image_path": str(image_path),
                "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                "segmentation_enabled": bool(self.backend.enable_sam),
                "detections": rows,
            }

    def conceptgraph_detections(self, payload: Dict[str, object]) -> Dict[str, object]:
        with self.lock:
            image_path = Path(str(payload.get("image_path") or ""))
            if not image_path.exists():
                raise ValueError("image_path does not exist: %s" % image_path)
            output_path = Path(str(payload.get("output_path") or ""))
            if not str(output_path):
                raise ValueError("output_path is required")
            classes = parse_classes(payload.get("classes")) if payload.get("classes") else self.backend.classes
            if tuple(classes) != tuple(self.backend.classes):
                self.backend.classes = tuple(classes)
            self.backend.box_threshold = float(payload.get("box_threshold", self.backend.box_threshold))
            self.backend.text_threshold = float(payload.get("text_threshold", self.backend.text_threshold))
            self.backend.nms_threshold = float(payload.get("nms_threshold", self.backend.nms_threshold))
            self.backend.set_enable_sam(True)

            rgb = load_rgb_image(image_path)
            detections = self.backend.detect(rgb)
            min_confidence = float(payload.get("min_confidence", 0.0))
            rows = [item for item in detections if item.bbox and item.mask is not None and float(item.confidence) >= min_confidence]
            image_crops, image_feats, text_feats = self._compute_clip_features(rgb, rows, classes)
            gobs = {
                "xyxy": np.asarray([item.bbox for item in rows], dtype=np.float32).reshape((-1, 4)),
                "confidence": np.asarray([float(item.confidence) for item in rows], dtype=np.float32),
                "class_id": np.asarray([class_id_for_label(item.label, classes) for item in rows], dtype=np.int64),
                "mask": np.asarray([np.asarray(item.mask, dtype=bool) for item in rows], dtype=bool)
                if rows
                else np.zeros((0, rgb.shape[0], rgb.shape[1]), dtype=bool),
                "classes": list(classes),
                "image_crops": image_crops,
                "image_feats": image_feats,
                "text_feats": text_feats,
                "tagging_caption": "service_precomputed",
                "tagging_text_prompt": ",".join(classes),
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(str(output_path), "wb") as handle:
                pickle.dump(gobs, handle)
            return {
                "ok": True,
                "image_path": str(image_path),
                "output_path": str(output_path),
                "image_size": [int(rgb.shape[1]), int(rgb.shape[0])],
                "detections": len(rows),
                "classes": list(classes),
                "clip_ready": True,
            }

    def clip_text(self, payload: Dict[str, object]) -> Dict[str, object]:
        with self.lock:
            texts_obj = payload.get("texts", payload.get("text", ""))
            if isinstance(texts_obj, str):
                texts = [texts_obj]
            elif isinstance(texts_obj, list):
                texts = [str(item) for item in texts_obj]
            else:
                raise ValueError("text or texts is required")
            texts = [" ".join(item.strip().split()) for item in texts if str(item).strip()]
            if not texts:
                raise ValueError("at least one non-empty text is required")
            features = self._compute_text_features(texts)
            return {
                "ok": True,
                "texts": texts,
                "features": features.astype(float).tolist(),
                "dim": int(features.shape[1]) if features.ndim == 2 else 0,
                "model": "open_clip:ViT-H-14/laion2b_s32b_b79k",
                "device": self.clip_device,
                "clip_ready": bool(self._clip_ready),
            }

    def _warmup(self) -> None:
        try:
            LOG.info("warming Grounded-SAM detection models")
            with self.lock:
                self.backend.warmup()
            LOG.info("Grounded-SAM detection warmup complete")
        except Exception as exc:
            LOG.warning("Grounded-SAM detection warmup did not fully complete: %s", exc)
        try:
            LOG.info("warming CLIP model on %s", self.clip_device)
            self._load_clip()
            LOG.info("CLIP warmup complete")
        except Exception as exc:
            LOG.warning("CLIP warmup did not fully complete: %s", exc)

    def _load_clip(self) -> None:
        with self.clip_lock:
            if self._clip_ready:
                return
            import open_clip
            import torch

            device = self.clip_device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"
            pretrained = "laion2b_s32b_b79k"
            if self.clip_checkpoint and self.clip_checkpoint.exists():
                pretrained = str(self.clip_checkpoint)
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-H-14", pretrained)
            self._clip_model = model.to(device).eval()
            self._clip_preprocess = preprocess
            self._clip_tokenizer = open_clip.get_tokenizer("ViT-H-14")
            self.clip_device = device
            self._clip_ready = True
            self._clip_error = ""

    def _compute_text_features(self, texts: List[str]) -> np.ndarray:
        try:
            self._load_clip()
        except Exception as exc:
            self._clip_ready = False
            self._clip_error = str(exc)
            LOG.warning("CLIP text feature extraction unavailable: %s", exc)
            raise BackendUnavailable("CLIP text feature extraction unavailable: %s" % exc)

        import torch

        assert self._clip_model is not None
        assert self._clip_tokenizer is not None
        with torch.no_grad():
            tokens = self._clip_tokenizer(texts).to(self.clip_device)
            text_features = self._clip_model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features.cpu().numpy().astype(np.float32)

    def _compute_clip_features(self, rgb: np.ndarray, detections, classes) -> tuple:
        if not detections:
            return [], np.zeros((0, 1024), dtype=np.float32), np.zeros((0, 1024), dtype=np.float32)
        try:
            self._load_clip()
        except Exception as exc:
            self._clip_ready = False
            self._clip_error = str(exc)
            LOG.warning("CLIP feature extraction unavailable: %s", exc)
            size = 1024
            return [], np.zeros((len(detections), size), dtype=np.float32), np.zeros((len(detections), size), dtype=np.float32)

        import torch
        from PIL import Image

        assert self._clip_model is not None
        assert self._clip_preprocess is not None
        assert self._clip_tokenizer is not None
        pil = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        image_crops = []
        preprocessed = []
        text_labels = []
        padding = 20
        width, height = pil.size
        for item in detections:
            x1, y1, x2, y2 = [float(v) for v in item.bbox]
            x1 = max(0.0, x1 - min(padding, x1))
            y1 = max(0.0, y1 - min(padding, y1))
            x2 = min(float(width), x2 + min(padding, width - x2))
            y2 = min(float(height), y2 + min(padding, height - y2))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = pil.crop((x1, y1, x2, y2))
            image_crops.append(crop)
            preprocessed.append(self._clip_preprocess(crop).unsqueeze(0))
            cid = class_id_for_label(item.label, classes)
            text_labels.append(classes[cid] if 0 <= cid < len(classes) else item.label)
        if not preprocessed:
            return [], np.zeros((0, 1024), dtype=np.float32), np.zeros((0, 1024), dtype=np.float32)
        with torch.no_grad():
            images = torch.cat(preprocessed, dim=0).to(self.clip_device)
            tokens = self._clip_tokenizer(text_labels).to(self.clip_device)
            image_features = self._clip_model.encode_image(images)
            text_features = self._clip_model.encode_text(tokens)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return image_crops, image_features.cpu().numpy(), text_features.cpu().numpy()


class Handler(BaseHTTPRequestHandler):
    service: GroundedSAMService

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._send_json(self.service.health())
            return
        self._send_json({"ok": False, "error": "not found"}, status=404)

    def do_POST(self) -> None:
        path = self.path.rstrip("/")
        if path not in {"/detect", "/conceptgraph_detections", "/clip_text"}:
            self._send_json({"ok": False, "error": "not found"}, status=404)
            return
        try:
            payload = self._read_json()
            if path == "/clip_text":
                result = self.service.clip_text(payload)
            elif path == "/conceptgraph_detections":
                result = self.service.conceptgraph_detections(payload)
            else:
                result = self.service.detect(payload)
            self._send_json(result)
        except BackendUnavailable as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=503)
        except Exception as exc:
            LOG.exception("detect failed")
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def log_message(self, fmt, *args) -> None:
        LOG.info("%s - %s", self.address_string(), fmt % args)

    def _read_json(self) -> Dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8") if raw else "{}")
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def _send_json(self, payload: Dict[str, object], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def load_rgb_image(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:80] or "item"


def class_id_for_label(label: str, classes) -> int:
    normalized = str(label or "").strip().lower().replace(" ", "_")
    for idx, item in enumerate(classes):
        if str(item).strip().lower().replace(" ", "_") == normalized:
            return idx
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--gsa-path", default=str(WORKTREE_ROOT / "deps" / "Grounded-Segment-Anything"))
    parser.add_argument("--classes", default=",".join(DEFAULT_INDOOR_CLASSES))
    parser.add_argument("--box-threshold", default=0.50, type=float)
    parser.add_argument("--text-threshold", default=0.25, type=float)
    parser.add_argument("--nms-threshold", default=0.50, type=float)
    parser.add_argument("--dino-device", default="cuda")
    parser.add_argument("--sam-device", default="cuda")
    parser.add_argument("--clip-device", default="cuda")
    parser.add_argument("--clip-checkpoint", default=str(WORKTREE_ROOT / "deps" / "conceptgraph_weights" / "open_clip_pytorch_model.bin"))
    parser.add_argument("--enable-sam", default="true")
    parser.add_argument("--warmup", default="true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="[%(asctime)s] %(levelname)s %(message)s")
    service = GroundedSAMService(
        gsa_path=Path(args.gsa_path),
        classes=parse_classes(args.classes),
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        nms_threshold=args.nms_threshold,
        dino_device=args.dino_device,
        sam_device=args.sam_device,
        enable_sam=parse_bool(args.enable_sam),
        clip_device=args.clip_device,
        clip_checkpoint=Path(args.clip_checkpoint) if args.clip_checkpoint else None,
    )
    Handler.service = service
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    LOG.info("Grounded-SAM service listening on http://%s:%d", args.host, args.port)
    LOG.info("health: %s", service.health())
    if parse_bool(args.warmup):
        threading.Thread(target=service._warmup, daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
