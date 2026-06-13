"""
nvidia_vision.py — NVIDIA Nemotron-Nano-12b Vision-Language Model
──────────────────────────────────────────────────────────────────
Model: nvidia/nemotron-nano-12b-v2-vl
Supports: PNG, JPG, JPEG, WEBP (images) · MP4, WEBM, MOV (video)

The model supports <think> mode for images and /no_think for videos.
Think tags are stripped from the final response automatically.
"""
import os
import base64
import logging
import re
import requests

logger = logging.getLogger(__name__)

NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"

SUPPORTED_FORMATS: dict[str, tuple[str, str]] = {
    "png":  ("image/png",  "image_url"),
    "jpg":  ("image/jpeg", "image_url"),
    "jpeg": ("image/jpeg", "image_url"),
    "webp": ("image/webp", "image_url"),
    "mp4":  ("video/mp4",  "video_url"),
    "webm": ("video/webm", "video_url"),
    "mov":  ("video/mov",  "video_url"),
}

IMAGE_EXTS = {k for k, (_, mt) in SUPPORTED_FORMATS.items() if mt == "image_url"}
VIDEO_EXTS = {k for k, (_, mt) in SUPPORTED_FORMATS.items() if mt == "video_url"}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def analyze_media(
    media_bytes: bytes,
    filename: str,
    query: str = "Describe what you see in detail.",
    max_tokens: int = 2048,
) -> str:
    """
    Analyze an image or video using NVIDIA Nemotron-Nano-12b VL.

    Args:
        media_bytes: Raw bytes of the media file
        filename:    Original filename — used to determine format
        query:       User question or instruction
        max_tokens:  Max tokens to generate

    Returns:
        Text answer from the model (think tags stripped)

    Raises:
        ValueError  for unsupported formats or missing key
        RuntimeError on API failures
    """
    api_key = os.getenv("NVIDIA_VISION_KEY", "")
    if not api_key:
        raise ValueError(
            "NVIDIA_VISION_KEY not set in .env — Vision Q&A unavailable"
        )

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '.{ext}'. "
            f"Images: {sorted(IMAGE_EXTS)} · Videos: {sorted(VIDEO_EXTS)}"
        )

    mime_type, media_type_key = SUPPORTED_FORMATS[ext]
    is_video = (media_type_key == "video_url")

    logger.info(f"NVIDIA Vision: {'video' if is_video else 'image'} — {filename}")

    # Encode media as base64 data URL
    b64_data = base64.b64encode(media_bytes).decode("utf-8")
    media_obj = {
        "type": media_type_key,
        media_type_key: {"url": f"data:{mime_type};base64,{b64_data}"},
    }

    content = [
        {"type": "text", "text": query},
        media_obj,
    ]

    # Videos only support /no_think; images benefit from /think for reasoning
    system_prompt = "/no_think" if is_video else "/think"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user",   "content": content},
    ]

    payload = {
        "model":             "nvidia/nemotron-nano-12b-v2-vl",
        "messages":          messages,
        "max_tokens":        max_tokens,
        "temperature":       0.7,
        "top_p":             1,
        "frequency_penalty": 0,
        "presence_penalty":  0,
        "stream":            False,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
        "Accept":        "application/json",
    }

    try:
        resp = requests.post(
            f"{NVIDIA_API_BASE}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        # Strip internal <think>…</think> reasoning from final answer
        return _THINK_RE.sub("", raw).strip()

    except requests.HTTPError:
        err_body = resp.text[:400]
        logger.error(f"NVIDIA Vision {resp.status_code}: {err_body}")
        raise RuntimeError(f"Vision analysis failed ({resp.status_code}): {err_body}")
    except Exception as exc:
        logger.error(f"NVIDIA Vision error: {exc}")
        raise RuntimeError(f"Vision analysis failed: {exc}")
