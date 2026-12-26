"""Groq speech-to-text helper for microphone recordings."""
from .config import settings


def transcribe_audio(audio_bytes: bytes, filename: str = "recording.wav",
                     mime_type: str = "audio/wav") -> str:
    """Transcribe a recorded audio clip using Groq's Whisper endpoint."""
    if not audio_bytes:
        raise ValueError("The audio recording is empty.")
    if not settings.groq_api_key:
        raise RuntimeError("Set GROQ_API_KEY in .env to enable speech transcription.")
    from groq import Groq

    result = Groq(api_key=settings.groq_api_key).audio.transcriptions.create(
        file=(filename, audio_bytes, mime_type),
        model=settings.groq_transcription_model,
        language=settings.groq_transcription_language or None,
        response_format="text",
    )
    if isinstance(result, str):
        transcript = result
    else:
        transcript = getattr(result, "text", "")
    return str(transcript or "").strip()
