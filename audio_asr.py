"""Whisper speech-to-text adapter used by the local desktop application."""
import torch
from transformers import pipeline

_asr_pipeline = None


def transcribe_audio(audio_path):
    """Return (transcript, error). The model loads once on first audio request."""
    global _asr_pipeline
    if not audio_path:
        return "", "سجّل مقطعاً أو ارفع ملفاً صوتياً أولاً."
    try:
        if _asr_pipeline is None:
            _asr_pipeline = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-small",
                device=0 if torch.cuda.is_available() else -1,
            )
        transcript = _asr_pipeline(
            audio_path, generate_kwargs={"task": "transcribe"}
        )["text"].strip()
    except Exception as exc:
        detail = str(exc)[:240]
        return "", (
            "تعذّر تفريغ التسجيل. تأكد من تثبيت المتطلبات وتوفر ffmpeg للصيغة المرفوعة. "
            f"التفاصيل: {detail}"
        )
    if not transcript:
        return "", "ما التقط Whisper كلاماً واضحاً. جرّب مقطعاً أوضح وأقصر."
    return transcript, None
