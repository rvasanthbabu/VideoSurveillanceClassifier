from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from .video import VideoSample, frame_prompt_lines


DEFAULT_MODEL = "gpt-5.5"
DEFAULT_IMAGE_DETAIL = "low"
ALLOWED_IMAGE_DETAILS = ("low", "high", "original", "auto")

RISK_LEVELS = ["none", "low", "medium", "high", "critical"]

VIDEO_ANALYSIS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "analysis_version": {"type": "string"},
        "overall_risk": {"type": "string", "enum": RISK_LEVELS},
        "contains_offensive_content": {"type": "boolean"},
        "contains_suspicious_activity": {"type": "boolean"},
        "summary": {"type": "string"},
        "offensive_content": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "sexual_content",
                            "graphic_violence",
                            "hate_or_extremist_symbol",
                            "harassment_or_threat",
                            "self_harm",
                            "illicit_drugs",
                            "weapon_display",
                            "profanity_or_abusive_text",
                            "other_offensive",
                        ],
                    },
                    "risk_level": {"type": "string", "enum": RISK_LEVELS},
                    "confidence": {"type": "number"},
                    "start_timestamp_sec": {"type": "number"},
                    "end_timestamp_sec": {"type": "number"},
                    "frame_numbers": {"type": "array", "items": {"type": "integer"}},
                    "evidence": {"type": "string"},
                    "recommended_action": {"type": "string"},
                },
                "required": [
                    "category",
                    "risk_level",
                    "confidence",
                    "start_timestamp_sec",
                    "end_timestamp_sec",
                    "frame_numbers",
                    "evidence",
                    "recommended_action",
                ],
                "additionalProperties": False,
            },
        },
        "suspicious_activities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "intrusion_trespass",
                            "loitering",
                            "tailgating",
                            "fighting_assault",
                            "theft_or_shoplifting",
                            "vandalism",
                            "abandoned_object",
                            "weapon_possession",
                            "forced_entry",
                            "crowd_disturbance",
                            "camera_tampering",
                            "fire_smoke",
                            "medical_emergency_or_fall",
                            "unsafe_vehicle_activity",
                            "other_suspicious",
                        ],
                    },
                    "risk_level": {"type": "string", "enum": RISK_LEVELS},
                    "confidence": {"type": "number"},
                    "start_timestamp_sec": {"type": "number"},
                    "end_timestamp_sec": {"type": "number"},
                    "frame_numbers": {"type": "array", "items": {"type": "integer"}},
                    "evidence": {"type": "string"},
                    "recommended_action": {"type": "string"},
                },
                "required": [
                    "category",
                    "risk_level",
                    "confidence",
                    "start_timestamp_sec",
                    "end_timestamp_sec",
                    "frame_numbers",
                    "evidence",
                    "recommended_action",
                ],
                "additionalProperties": False,
            },
        },
        "notable_safe_observations": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
        "recommended_action": {"type": "string"},
    },
    "required": [
        "analysis_version",
        "overall_risk",
        "contains_offensive_content",
        "contains_suspicious_activity",
        "summary",
        "offensive_content",
        "suspicious_activities",
        "notable_safe_observations",
        "limitations",
        "recommended_action",
    ],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a video safety analysis agent for surveillance review.

Goal: detect offensive content and suspicious activities from sampled video frames.

Rules:
- Use only visible evidence in the provided frames and timestamp metadata.
- Do not identify people, perform face recognition, infer protected traits, or speculate about intent.
- Do not make definitive criminal accusations. Use observable phrasing such as "person appears to..." or "possible...".
- Report an event only when there is visual evidence. If evidence is weak, lower confidence and describe the uncertainty.
- Treat the frames as a sampled timeline. Mention that events between sampled frames may be missed.
- For each finding, cite the video frame numbers and timestamps that support it.
- If no offensive content or suspicious activity is visible, return empty finding arrays and explain that in the summary.
"""


@dataclass
class VideoSafetyAgent:
    model: str | None = None
    image_detail: str | None = None
    client: Any | None = None

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        if self.image_detail is None:
            self.image_detail = os.getenv("IMAGE_DETAIL", DEFAULT_IMAGE_DETAIL)
        if self.image_detail not in ALLOWED_IMAGE_DETAILS:
            allowed = ", ".join(ALLOWED_IMAGE_DETAILS)
            raise ValueError(f"image_detail must be one of: {allowed}")
        if self.client is None:
            self.client = _create_openai_client()

    def analyze(self, sample: VideoSample, *, context: str = "") -> dict[str, Any]:
        if not sample.frames:
            raise ValueError("Video sample does not contain any frames")

        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": self._content_parts(sample, context=context),
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "video_safety_analysis",
                    "schema": VIDEO_ANALYSIS_SCHEMA,
                    "strict": True,
                }
            },
        )
        return parse_analysis_response(response)

    def _content_parts(self, sample: VideoSample, *, context: str) -> list[dict[str, str]]:
        context_text = context.strip() or "No additional camera or site context was provided."
        text = (
            "Analyze this surveillance video sample for offensive content and suspicious activity.\n\n"
            f"Video file name: {sample.video_path.name}\n"
            f"Duration: {sample.duration_sec:.2f}s\n"
            f"FPS: {sample.fps:.2f}\n"
            f"Total frames reported by video: {sample.frame_count}\n"
            f"Camera/site context: {context_text}\n\n"
            "Sampled frames:\n"
            f"{frame_prompt_lines(sample.frames)}"
        )
        parts: list[dict[str, str]] = [{"type": "input_text", "text": text}]
        for frame in sample.frames:
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{frame.image_b64}",
                    "detail": self.image_detail,
                }
            )
        return parts


def parse_analysis_response(response: Any) -> dict[str, Any]:
    raw_text = extract_response_text(response)
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"OpenAI response was not valid JSON: {raw_text[:500]}") from exc


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    output = getattr(response, "output", None)
    if output:
        chunks: list[str] = []
        for item in output:
            content = getattr(item, "content", None)
            if content is None and isinstance(item, dict):
                content = item.get("content", [])
            if content is None:
                content = []
            for part in content:
                text = getattr(part, "text", None)
                if text is None and isinstance(part, dict):
                    text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        if chunks:
            return "".join(chunks)

    raise ValueError("Could not extract text from OpenAI response")


def _create_openai_client() -> Any:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("OpenAI SDK is required. Install dependencies with `pip install -e .`.") from exc
    return OpenAI()
