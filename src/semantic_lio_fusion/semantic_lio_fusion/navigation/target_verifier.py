from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from typing import Dict, List, Optional, Protocol

import numpy as np

from semantic_lio_fusion.navigation.llm_client import OpenAICompatibleChatClient, parse_json_response


@dataclass(frozen=True)
class VerificationResult:
    found: bool
    confidence: float = 0.0
    reason: str = ""
    raw_response: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "found": self.found,
            "confidence": self.confidence,
            "reason": self.reason,
            "raw_response": self.raw_response,
        }


class TargetVerifier(Protocol):
    def verify(self, goal: str, images: List[np.ndarray], context: Optional[str] = None) -> VerificationResult:
        ...


class NoopTargetVerifier:
    """Default verifier for dry-run or no-VLM runs."""

    def __init__(self, default_found: bool = False) -> None:
        self.default_found = default_found

    def verify(self, goal: str, images: List[np.ndarray], context: Optional[str] = None) -> VerificationResult:
        return VerificationResult(
            found=self.default_found,
            confidence=0.0,
            reason="no target verifier configured",
        )


class TextLLMTargetVerifier:
    """Optional verifier over world/object context when image input is unavailable."""

    def __init__(self, client: OpenAICompatibleChatClient, min_confidence: float = 0.65) -> None:
        self.client = client
        self.min_confidence = float(min_confidence)

    def verify(self, goal: str, images: List[np.ndarray], context: Optional[str] = None) -> VerificationResult:
        if not self.client.available:
            return VerificationResult(found=False, confidence=0.0, reason="LLM API key is not configured")
        messages = [
            {
                "role": "system",
                "content": (
                    "你是服务机器人目标验证器。你只能根据给定的世界模型文本判断目标是否已被语义地图支持。"
                    "不要声称看到了图像。不要输出导航指令。只输出一行JSON对象，格式为 "
                    "{\"found\":true或false,\"confidence\":0到1,\"reason\":\"简短原因\"}。"
                ),
            },
            {
                "role": "user",
                "content": (
                    "目标: %s\n\n世界模型摘要:\n%s\n\n"
                    "如果摘要中的语义对象明确匹配目标，则 found=true；否则 found=false。"
                )
                % (goal, context or ""),
            },
        ]
        try:
            content, _ = self.client.chat(messages, max_tokens=256, temperature=0.0)
            data = parse_json_response(content)
            confidence = clamp01(float(data.get("confidence", 0.0)))
            found = bool(data.get("found", False)) and confidence >= self.min_confidence
            return VerificationResult(
                found=found,
                confidence=confidence,
                reason=str(data.get("reason", "")),
                raw_response=content,
            )
        except Exception as exc:
            return VerificationResult(found=False, confidence=0.0, reason="LLM verification failed: %s" % exc)


class VLMTargetVerifier:
    """Optional image verifier through an OpenAI-compatible vision/chat endpoint."""

    def __init__(
        self,
        client: OpenAICompatibleChatClient,
        min_confidence: float = 0.65,
        max_image_side: int = 640,
    ) -> None:
        self.client = client
        self.min_confidence = float(min_confidence)
        self.max_image_side = int(max_image_side)

    def verify(self, goal: str, images: List[np.ndarray], context: Optional[str] = None) -> VerificationResult:
        if not self.client.available:
            return VerificationResult(found=False, confidence=0.0, reason="VLM API key is not configured")
        if not images:
            return VerificationResult(found=False, confidence=0.0, reason="no RGB image available for verification")

        image_url = encode_image_data_url(images[-1], max_side=self.max_image_side)
        prompt = {
            "goal": goal,
            "context": context or "",
            "required_output": {
                "found": "boolean",
                "confidence": "0.0-1.0",
                "reason": "short Chinese explanation",
            },
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "你是服务机器人目标验证器。只判断当前图像中是否能确认目标存在。"
                    "不输出导航指令，不输出速度。必须只输出JSON对象。"
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": str(prompt)},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ]
        try:
            content, _ = self.client.chat(messages, max_tokens=256, temperature=0.0)
            data = parse_json_response(content)
            confidence = clamp01(float(data.get("confidence", 0.0)))
            found = bool(data.get("found", False)) and confidence >= self.min_confidence
            return VerificationResult(
                found=found,
                confidence=confidence,
                reason=str(data.get("reason", "")),
                raw_response=content,
            )
        except Exception as exc:
            if "image_url" in str(exc) and "not supported" in str(exc):
                return VerificationResult(
                    found=False,
                    confidence=0.0,
                    reason="VLM image verification is not supported by the configured chat endpoint",
                )
            return VerificationResult(
                found=False,
                confidence=0.0,
                reason="VLM verification failed: %s" % exc,
            )


def encode_image_data_url(image: np.ndarray, max_side: int = 640) -> str:
    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError("Pillow is required for VLM image encoding") from exc

    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError("image must be HxW or HxWxC")
    array = array[:, :, :3].astype(np.uint8, copy=False)
    pil = Image.fromarray(array, mode="RGB")
    if max(pil.size) > max_side:
        pil.thumbnail((max_side, max_side))
    buffer = BytesIO()
    pil.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def clamp01(value: float) -> float:
    return min(max(value, 0.0), 1.0)
