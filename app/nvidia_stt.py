"""
nvidia_stt.py — NVIDIA Parakeet Automatic Speech Recognition
─────────────────────────────────────────────────────────────
Priority:
  1. NVIDIA parakeet-1.1b-rnnt-multilingual-asr  (multilingual, default)
  2. NVIDIA parakeet-ctc-0.6b-zh-tw              (Chinese Traditional)
  3. Groq  whisper-large-v3-turbo                (fallback)
"""
import os
import logging
import requests

logger = logging.getLogger(__name__)

NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"

AUDIO_MIME = {
    "wav":  "audio/wav",
    "mp3":  "audio/mpeg",
    "m4a":  "audio/mp4",
    "ogg":  "audio/ogg",
    "flac": "audio/flac",
    "webm": "audio/webm",
}


def _groq_fallback(audio_bytes: bytes, filename: str, language: str) -> str:
    """Fallback transcription via Groq Whisper."""
    try:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY", "")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set — no STT fallback available")
        client = Groq(api_key=api_key)
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
        mime = AUDIO_MIME.get(ext, "audio/wav")
        result = client.audio.transcriptions.create(
            file=(filename, audio_bytes, mime),
            model="whisper-large-v3-turbo",
            language=None if language == "auto" else language,
            response_format="text",
        )
        return (result if isinstance(result, str) else result.text).strip()
    except Exception as exc:
        logger.error(f"Groq STT fallback failed: {exc}")
        raise RuntimeError(f"All STT backends failed. Last error: {exc}")


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language: str = "en",
) -> str:
    """
    Transcribe audio bytes to text.

    Args:
        audio_bytes: Raw audio bytes (WAV, MP3, M4A, OGG, FLAC, WEBM)
        filename:    Original filename — used to infer MIME type
        language:    BCP-47 code ('en', 'zh', 'zh-tw', 'auto', ...)

    Returns:
        Transcribed text string
    """
    lang = language.lower().replace("-", "_")

    # Pick key + model
    if lang in ("zh", "zh_tw", "zh_cn", "chinese"):
        api_key = os.getenv("NVIDIA_STT_KEY_ZH_TW", "")
        model   = "nvidia/parakeet-ctc-0.6b-zh-tw"
    else:
        api_key = os.getenv("NVIDIA_STT_KEY_MULTILINGUAL", "")
        model   = "nvidia/parakeet-1.1b-rnnt-multilingual-asr"

    ext  = filename.rsplit(".", 1)[-1].lower() if "." in filename else "wav"
    mime = AUDIO_MIME.get(ext, "audio/wav")

    if not api_key:
        logger.warning("NVIDIA STT key not set — falling back to Groq Whisper")
        return _groq_fallback(audio_bytes, filename, language)

    url     = f"{NVIDIA_API_BASE}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}
    files   = {"file": (filename, audio_bytes, mime)}
    data    = {"model": model}

    try:
        resp = requests.post(url, headers=headers, files=files, data=data, timeout=60)
        resp.raise_for_status()
        return resp.json().get("text", "").strip()
    except Exception as exc:
        logger.warning(f"NVIDIA STT failed ({exc}) — falling back to Groq Whisper")
        return _groq_fallback(audio_bytes, filename, language)
