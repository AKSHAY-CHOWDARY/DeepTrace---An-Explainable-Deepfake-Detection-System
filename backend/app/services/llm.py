from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from urllib import error, request

from app.settings import env_str

PROMPT_TEMPLATE = """You are explaining a deepfake detection result to a regular user.

Model verdict:
- Prediction: {prediction}
- Confidence: {confidence:.4f}

You are also given Grad-CAM visualization frames from the detector.

Write a detailed explanation in simple, easy-to-understand language.
The explanation should feel natural and human, not robotic or overly academic.
Use plain words, but give enough detail so the user understands what the model may be noticing.

Aim for 2 to 4 medium-length paragraphs.
Explain:
1. what the model result means,
2. which visible issues may have influenced the decision,
3. why those issues can be signs of manipulation,
4. and how confident the result seems based on the score.

If helpful, mention things like:
- unnatural face blending
- strange lighting
- blurry or inconsistent skin texture
- odd edges around facial features
- facial details changing in an unusual way
- movements or expressions that do not look fully natural

Only describe what is likely based on the model result and frames.
Do not overclaim, and make it clear this is a model-based explanation rather than absolute proof.
"""


@dataclass
class LLMResponse:
    text: str


class HuggingFaceQwenVLExplainer:
    def __init__(self) -> None:
        self.api_token = env_str("HF_API_TOKEN")
        self.model_name = env_str("HF_MODEL", "Qwen/Qwen3-VL-8B-Instruct:novita")
        self.api_url = env_str("HF_API_URL", "https://router.huggingface.co/v1/chat/completions")
        self.max_frames = self._read_max_frames()
        self.enabled = bool(self.api_token)

    def explain(
        self,
        prediction: str,
        confidence: float,
        frame_paths: list[Path],
    ) -> LLMResponse:
        if not self.enabled:
            fallback = (
                "Qwen-VL explanation is unavailable because HF_API_TOKEN is not set. "
                "Set a Hugging Face token to receive a generated multimodal explanation."
            )
            return LLMResponse(text=fallback)

        prompt = PROMPT_TEMPLATE.format(prediction=prediction, confidence=confidence)
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": self._build_content(prompt, frame_paths),
                }
            ],
            "max_tokens": 320,
            "temperature": 0.3,
        }

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(self.api_url, data=data, headers=headers, method="POST")

        try:
            with request.urlopen(req, timeout=60) as response:
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Hugging Face request failed with HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Unable to reach Hugging Face API: {exc.reason}") from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Hugging Face API returned invalid JSON.") from exc

        text = self._extract_text(parsed).strip()
        if not text:
            text = "The model produced a result, but no textual explanation was returned by Qwen-VL."
        return LLMResponse(text=text)

    def _build_content(self, prompt: str, frame_paths: list[Path]) -> list[dict[str, object]]:
        content: list[dict[str, object]] = [{"type": "text", "text": prompt}]
        for frame_path in frame_paths[: self.max_frames]:
            if not frame_path.exists():
                continue
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": self._to_data_url(frame_path)},
                }
            )
        return content

    def _to_data_url(self, frame_path: Path) -> str:
        mime_type = mimetypes.guess_type(frame_path.name)[0] or "image/png"
        encoded = base64.b64encode(frame_path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    def _read_max_frames(self) -> int:
        raw_value = env_str("HF_MAX_FRAMES", "4")
        try:
            return max(1, int(raw_value))
        except ValueError:
            return 4

    def _extract_text(self, payload: dict[str, object]) -> str:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            return ""

        message = first_choice.get("message")
        if not isinstance(message, dict):
            return ""

        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(parts)
        return ""
