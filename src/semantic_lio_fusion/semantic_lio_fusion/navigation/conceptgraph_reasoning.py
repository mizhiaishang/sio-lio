from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from semantic_lio_fusion.navigation.world_model import Frontier, SemanticObject2D, WorldModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAMBA_ROOT_PREFIX = PROJECT_ROOT.parent / "deps" / "micromamba-root"
DEFAULT_ENCODER = PROJECT_ROOT / "tools" / "conceptgraph_encode_text.py"


class ConceptGraphFeatureScorer:
    """Scores semantic objects/frontiers with ConceptGraph CLIP object features."""

    def __init__(
        self,
        enabled: bool = True,
        cache_dir: Optional[Path] = None,
        encoder_script: Path = DEFAULT_ENCODER,
        mamba_root_prefix: Path = DEFAULT_MAMBA_ROOT_PREFIX,
        conceptgraph_env: str = "conceptgraph",
        device: str = "cuda",
        hf_endpoint: str = "https://hf-mirror.com",
        checkpoint_path: str = "",
        timeout_sec: float = 120.0,
        class_weight: float = 0.35,
        clip_weight: float = 0.65,
        require_features: bool = True,
        native_only: bool = True,
        expected_feature_dim: int = 1024,
        allowed_feature_models: Sequence[str] = ("conceptgraph_native_openclip", "conceptgraph_clip"),
        frontier_radius_m: float = 3.5,
        frontier_distance_decay_m: float = 2.0,
        clip_service_url: str = "http://127.0.0.1:8765",
        prefer_clip_service: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.cache_dir = Path(cache_dir or "/tmp/semantic_lio_conceptgraph_reasoning")
        self.encoder_script = Path(encoder_script)
        self.mamba_root_prefix = Path(mamba_root_prefix)
        self.conceptgraph_env = str(conceptgraph_env)
        self.device = str(device)
        self.hf_endpoint = str(hf_endpoint or "")
        self.checkpoint_path = str(checkpoint_path or "")
        self.timeout_sec = float(timeout_sec)
        self.class_weight = float(class_weight)
        self.clip_weight = float(clip_weight)
        self.require_features = bool(require_features)
        self.native_only = bool(native_only)
        self.expected_feature_dim = int(expected_feature_dim)
        self.allowed_feature_models = tuple(str(item).lower() for item in allowed_feature_models if str(item).strip())
        self.frontier_radius_m = float(frontier_radius_m)
        self.frontier_distance_decay_m = max(float(frontier_distance_decay_m), 1e-3)
        self.clip_service_url = str(clip_service_url or "").rstrip("/")
        self.prefer_clip_service = bool(prefer_clip_service)
        self._text_feature_cache: Dict[str, np.ndarray] = {}
        self._object_feature_cache: Dict[Tuple[str, str, str], Tuple[Optional[np.ndarray], Dict[str, object]]] = {}
        self.last_status: Dict[str, object] = {
            "enabled": self.enabled,
            "backend": "conceptgraph_clip",
            "native_only": self.native_only,
            "require_features": self.require_features,
            "expected_feature_dim": self.expected_feature_dim,
            "allowed_feature_models": list(self.allowed_feature_models),
            "prefer_clip_service": self.prefer_clip_service,
            "clip_service_url": self.clip_service_url,
        }

    def score_object_candidate(
        self,
        goal_text: str,
        obj: SemanticObject2D,
        fallback_score: float,
        fallback_reason: str,
    ) -> Tuple[float, str, Dict[str, object]]:
        if not self.enabled:
            return fallback_score, fallback_reason, {"conceptgraph_used": False, "reason": "disabled"}
        text_feature = self.text_feature(goal_text)
        if text_feature is None:
            return 0.0, "目标文本无法编码为ConceptGraph OpenCLIP特征，拒绝用轻量标签分数代替", {
                "conceptgraph_used": False,
                "reason": "missing target text feature",
                "required": True,
            }
        object_feature, feature_status = self.object_feature_with_status(obj)
        class_score = class_text_score(goal_text, obj)
        clip_score = cosine_similarity(text_feature, object_feature)
        if clip_score is None:
            if self.require_features:
                return 0.0, "ConceptGraph神经语义匹配要求原生对象CLIP特征，但该对象不满足要求，拒绝用轻量标签分数代替: %s" % feature_status.get("reason", "feature unavailable"), {
                    "conceptgraph_used": False,
                    "reason": feature_status.get("reason", "missing ConceptGraph CLIP feature"),
                    "required": True,
                    "class_score": class_score,
                    "feature_status": feature_status,
                }
            return fallback_score, fallback_reason, {
                "conceptgraph_used": False,
                "reason": feature_status.get("reason", "missing ConceptGraph CLIP feature"),
                "class_score": class_score,
                "feature_status": feature_status,
            }
        neural_score = normalize_clip_score(clip_score)
        clip_weight = max(0.0, self.clip_weight)
        class_weight = max(0.0, self.class_weight)
        weight_sum = max(clip_weight + class_weight, 1e-6)
        combined = (clip_weight * neural_score + class_weight * class_score) / weight_sum
        confidence = max(0.0, min(float(obj.confidence), 1.0))
        score = float(combined * max(confidence, 0.2))
        reason = (
            "原生ConceptGraph神经语义匹配: 目标文本与对象OpenCLIP特征相似度=%.3f，"
            "神经得分=%.3f，类别文字仅作解释=%.3f，对象置信度=%.3f，综合得分=%.3f；对象标签=%s"
            % (clip_score, neural_score, class_score, confidence, score, obj.label)
        )
        metadata = {
            "conceptgraph_used": True,
            "clip_similarity": round(float(clip_score), 4),
            "neural_score": round(float(neural_score), 4),
            "class_score": round(float(class_score), 4),
            "combined_score": round(float(score), 4),
            "feature_model": feature_status.get("model") or obj.feature_model,
            "feature_status": feature_status,
        }
        return score, reason, metadata

    def score_frontier(self, goal_text: str, frontier: Frontier, world: WorldModel) -> Tuple[float, str, list]:
        if not self.enabled:
            return frontier.semantic_score, "ConceptGraph神经语义评分未启用", []
        text_feature = self.text_feature(goal_text)
        if text_feature is None:
            return 0.0, "目标文本无法编码为ConceptGraph OpenCLIP特征，当前探索边界不使用轻量语义分", []
        center = np.asarray(frontier.centroid_world, dtype=float)
        evidence = []
        total = 0.0
        for obj in world.objects_near(frontier.centroid_world, self.frontier_radius_m):
            object_feature, feature_status = self.object_feature_with_status(obj)
            clip_score = cosine_similarity(text_feature, object_feature)
            if clip_score is None:
                continue
            distance = float(np.linalg.norm(center - np.asarray(obj.position, dtype=float)))
            distance_weight = float(np.exp(-distance / self.frontier_distance_decay_m))
            confidence = max(0.0, min(float(obj.confidence), 1.0))
            contribution = normalize_clip_score(clip_score) * distance_weight * max(confidence, 0.2)
            total += contribution
            evidence.append(
                {
                    "id": obj.id,
                    "label": obj.label,
                    "clip_similarity": round(float(clip_score), 4),
                    "distance_m": round(distance, 2),
                    "confidence": round(confidence, 3),
                    "contribution": round(float(contribution), 4),
                    "feature_model": feature_status.get("model") or obj.feature_model,
                    "feature_dim": feature_status.get("dim"),
                }
            )
        evidence.sort(key=lambda item: item["contribution"], reverse=True)
        if not evidence:
            return 0.0, "该探索边界附近没有可用的原生ConceptGraph对象CLIP证据，语义收益记为0", []
        reason = "ConceptGraph对象图推理: %s" % "；".join(
            "%s(%s) 相似度 %.3f 距离 %.2fm 贡献 %.3f"
            % (
                item["label"],
                item["id"],
                item["clip_similarity"],
                item["distance_m"],
                item["contribution"],
            )
            for item in evidence[:4]
        )
        return float(total), reason, evidence

    def text_feature(self, text: str) -> Optional[np.ndarray]:
        clean = " ".join(str(text or "").strip().split())
        if not clean:
            return None
        if clean in self._text_feature_cache:
            return self._text_feature_cache[clean]
        cache_key = hashlib.sha1(clean.encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / "text_features" / ("%s.npy" % cache_key)
        if cache_path.exists():
            feature = load_feature(cache_path)
            if feature is not None:
                self._text_feature_cache[clean] = feature
                return feature
        if self.prefer_clip_service and self.clip_service_url:
            feature = self._text_feature_from_service(clean)
            if feature is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(cache_path), feature.astype(np.float32))
                self._text_feature_cache[clean] = feature
                return feature
        if not self.encoder_script.exists():
            self.last_status = {"enabled": self.enabled, "backend": "conceptgraph_clip", "error": "encoder script missing"}
            return None
        with tempfile.TemporaryDirectory(prefix="semantic_lio_cg_text_") as tmp:
            output_path = Path(tmp) / "text.npy"
            env = os.environ.copy()
            env["MAMBA_ROOT_PREFIX"] = str(self.mamba_root_prefix)
            if self.hf_endpoint and not env.get("HF_ENDPOINT"):
                env["HF_ENDPOINT"] = self.hf_endpoint
            micromamba_bin = self.mamba_root_prefix.parent / "micromamba-bin" / "micromamba"
            if not micromamba_bin.exists():
                micromamba_bin = Path("/usr/local/bin/micromamba")
            cmd = [
                str(micromamba_bin),
                "run",
                "-n",
                self.conceptgraph_env,
                "python",
                str(self.encoder_script),
                "--text",
                clean,
                "--output",
                str(output_path),
                "--device",
                self.device,
            ]
            if self.checkpoint_path:
                cmd.extend(["--checkpoint", self.checkpoint_path])
            started = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                    timeout=self.timeout_sec,
                )
                self.last_status = {
                    "enabled": self.enabled,
                    "backend": "conceptgraph_clip",
                    "text": clean,
                    "returncode": proc.returncode,
                    "duration_sec": time.monotonic() - started,
                    "output": compact_log(proc.stdout),
                }
                if proc.returncode != 0:
                    return None
                feature = load_feature(output_path)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(cache_path), feature.astype(np.float32))
                self._text_feature_cache[clean] = feature
                return feature
            except Exception as exc:
                self.last_status = {
                    "enabled": self.enabled,
                    "backend": "conceptgraph_clip",
                    "text": clean,
                    "error": str(exc),
                    "duration_sec": time.monotonic() - started,
                }
                return None

    def _text_feature_from_service(self, text: str) -> Optional[np.ndarray]:
        started = time.monotonic()
        payload = json.dumps({"text": text}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.clip_service_url + "/clip_text",
            data=payload,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                data = json.loads(response.read().decode("utf-8"))
            rows = data.get("features", [])
            if not bool(data.get("ok", False)) or not rows:
                self.last_status = {
                    "enabled": self.enabled,
                    "backend": "grounded_sam_service_openclip",
                    "text": text,
                    "error": str(data.get("error") or "empty feature payload"),
                    "duration_sec": time.monotonic() - started,
                }
                return None
            feature = np.asarray(rows[0], dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(feature))
            if norm <= 1e-8 or not np.isfinite(norm):
                raise ValueError("zero-norm CLIP text feature")
            feature = feature / norm
            self.last_status = {
                "enabled": self.enabled,
                "backend": "grounded_sam_service_openclip",
                "text": text,
                "duration_sec": time.monotonic() - started,
                "dim": int(feature.shape[0]),
                "device": data.get("device", ""),
                "gpu_resident": True,
            }
            return feature
        except Exception as exc:
            self.last_status = {
                "enabled": self.enabled,
                "backend": "grounded_sam_service_openclip",
                "text": text,
                "error": str(exc),
                "duration_sec": time.monotonic() - started,
                "fallback": "conceptgraph_encode_text.py",
            }
            return None

    def object_feature(self, obj: SemanticObject2D) -> Optional[np.ndarray]:
        return self.object_feature_with_status(obj)[0]

    def object_feature_with_status(self, obj: SemanticObject2D) -> Tuple[Optional[np.ndarray], Dict[str, object]]:
        key = (obj.id, obj.feature_path or "", obj.feature_model or "")
        if key in self._object_feature_cache:
            return self._object_feature_cache[key]
        status = {
            "object_id": obj.id,
            "source": obj.source,
            "model": obj.feature_model,
            "path": obj.feature_path,
            "native_only": self.native_only,
        }
        if self.native_only and obj.source and obj.source != "conceptgraph_scene_graph":
            status.update({"ok": False, "reason": "object source is not ConceptGraph scene graph"})
            result = (None, status)
            self._object_feature_cache[key] = result
            return result
        model = str(obj.feature_model or "").lower()
        if self.native_only and self.allowed_feature_models:
            if not any(allowed in model for allowed in self.allowed_feature_models):
                status.update({"ok": False, "reason": "feature model is not an allowed native ConceptGraph model"})
                result = (None, status)
                self._object_feature_cache[key] = result
                return result
        path = Path(obj.feature_path) if obj.feature_path else None
        if path is None:
            status.update({"ok": False, "reason": "missing feature_path"})
            result = (None, status)
            self._object_feature_cache[key] = result
            return result
        feature = load_feature(path)
        if feature is None:
            status.update({"ok": False, "reason": "feature file missing, unreadable, or zero norm"})
            result = (None, status)
            self._object_feature_cache[key] = result
            return result
        dim = int(feature.shape[0])
        status["dim"] = dim
        if self.expected_feature_dim > 0 and dim != self.expected_feature_dim:
            status.update({"ok": False, "reason": "feature dimension does not match native ConceptGraph OpenCLIP"})
            result = (None, status)
            self._object_feature_cache[key] = result
            return result
        status.update({"ok": True, "reason": "native ConceptGraph feature accepted"})
        result = (feature, status)
        self._object_feature_cache[key] = result
        return result


def load_feature(path: Path) -> Optional[np.ndarray]:
    try:
        arr = np.load(str(path), allow_pickle=False).astype(np.float32)
    except Exception:
        return None
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return arr / norm


def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    av = np.asarray(a, dtype=np.float32).reshape(-1)
    bv = np.asarray(b, dtype=np.float32).reshape(-1)
    if av.shape != bv.shape:
        return None
    return float(np.dot(av, bv) / max(float(np.linalg.norm(av) * np.linalg.norm(bv)), 1e-8))


def normalize_clip_score(value: float) -> float:
    # OpenCLIP text/object similarities are often modest; keep negative matches
    # from adding semantic value and stretch positive evidence into [0, 1].
    return max(0.0, min((float(value) + 0.05) / 0.35, 1.0))


def class_text_score(goal_text: str, obj: SemanticObject2D) -> float:
    goal_tokens = token_set(goal_text)
    object_text = " ".join([obj.label, obj.caption, " ".join(obj.class_names)])
    object_tokens = token_set(object_text)
    if not goal_tokens or not object_tokens:
        return 0.0
    if compact(goal_text) and compact(goal_text) in compact(object_text):
        return 1.0
    return float(len(goal_tokens & object_tokens) / max(len(goal_tokens), 1))


def token_set(text: str) -> set:
    import re

    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text or ""))
    normalized = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", " ", normalized)
    return {token.lower() for token in normalized.split() if token}


def compact(text: str) -> str:
    import re

    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", str(text or "").lower())


def compact_log(text: str, max_chars: int = 800) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3] + "..."


def conceptgraph_status_payload(scorer: Optional[ConceptGraphFeatureScorer]) -> Dict[str, object]:
    if scorer is None:
        return {"enabled": False}
    payload = dict(scorer.last_status)
    payload["enabled"] = scorer.enabled
    payload["feature_model"] = "ConceptGraph OpenCLIP ViT-H-14/laion2b_s32b_b79k"
    payload["native_only"] = scorer.native_only
    payload["require_features"] = scorer.require_features
    payload["expected_feature_dim"] = scorer.expected_feature_dim
    payload["allowed_feature_models"] = list(scorer.allowed_feature_models)
    payload["class_weight"] = scorer.class_weight
    payload["clip_weight"] = scorer.clip_weight
    return payload
