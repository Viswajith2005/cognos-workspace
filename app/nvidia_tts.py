"""
nvidia_tts.py — NVIDIA Magpie TTS Multilingual
─────────────────────────────────────────────────
Model: magpie-tts-multilingual
Endpoint: POST https://integrate.api.nvidia.com/v1/audio/speech
Returns: raw WAV bytes
"""
import os
import re
import logging
import requests

logger = logging.getLogger(__name__)

NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"

# Voice IDs for magpie-tts-multilingual
VOICE_DEFAULTS = {
    "en":  "en-US-female-1",
    "zh":  "zh-CN-female-1",
    "ja":  "ja-JP-female-1",
    "ko":  "ko-KR-female-1",
    "fr":  "fr-FR-female-1",
    "de":  "de-DE-female-1",
    "es":  "es-ES-female-1",
    "pt":  "pt-BR-female-1",
    "it":  "it-IT-female-1",
    "ru":  "ru-RU-female-1",
    "ar":  "ar-SA-female-1",
    "hi":  "hi-IN-female-1",
}

_MD_STRIP = re.compile(
    r"```.*?```|`[^`]+`|#{1,6}\s|(\*\*|__)(.*?)\1|(\*|_)(.*?)\3|\[([^\]]+)\]\([^)]+\)|!\[[^\]]*\]\([^)]+\)|>\s|[-*+]\s|\d+\.\s",
    re.DOTALL,
)


def strip_markdown(text: str) -> str:
    """Remove markdown syntax before TTS so it isn't read aloud."""
    clean = _MD_STRIP.sub(lambda m: m.group(2) or m.group(4) or m.group(5) or "", text)
    clean = re.sub(r"\n{3,}", "\n\n", clean)
    return clean.strip()


def synthesize_speech(
    text: str,
    language: str = "en",
    voice: str = None,
    response_format: str = "wav",
) -> bytes:
    """
    Synthesize speech using NVIDIA Magpie TTS Multilingual.

    Args:
        text:            Text to speak (markdown stripped automatically)
        language:        BCP-47 language hint ('en', 'zh', 'fr', …)
        voice:           Optional explicit voice ID
        response_format: 'wav' (default) or 'mp3'

    Returns:
        Raw audio bytes (WAV or MP3)

    Raises:
        RuntimeError if synthesis fails
    """
    api_key = os.getenv("NVIDIA_TTS_KEY", "")
    if not api_key:
        raise ValueError(
            "NVIDIA_TTS_KEY not set in .env — Text-to-Speech unavailable"
        )

    clean_text = strip_markdown(text)[:2048]
    if not clean_text:
        raise ValueError("Text is empty after markdown stripping")

    lang_code     = language.lower().split("-")[0]
    selected_voice = voice or VOICE_DEFAULTS.get(lang_code, VOICE_DEFAULTS["en"])

    url     = f"{NVIDIA_API_BASE}/audio/speech"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":           "magpie-tts-multilingual",
        "input":           clean_text,
        "voice":           selected_voice,
        "response_format": response_format,
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.content  # raw audio bytes
    except requests.HTTPError:
        err_body = resp.text[:300]
        logger.error(f"NVIDIA TTS {resp.status_code}: {err_body}")
        raise RuntimeError(f"TTS failed ({resp.status_code}): {err_body}")
    except Exception as exc:
        logger.error(f"NVIDIA TTS error: {exc}")
        raise RuntimeError(f"TTS failed: {exc}")
