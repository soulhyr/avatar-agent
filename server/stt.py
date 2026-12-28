"""Speech-to-text providers."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("avatar.stt")


class WhisperSTT:
    """Local transcription with faster-whisper."""

    def __init__(self, model: str = "auto", language: str = "ko") -> None:
        import ctranslate2
        from faster_whisper import WhisperModel

        has_gpu = ctranslate2.get_cuda_device_count() > 0
        if model == "auto":
            model = "large-v3-turbo" if has_gpu else "small"
        device = "cuda" if has_gpu else "cpu"
        compute = "float16" if has_gpu else "int8"
        log.info("loading whisper model %s on %s (%s)", model, device, compute)
        self.model = WhisperModel(model, device=device, compute_type=compute)
        self.language = None if language in ("", "auto") else language
        self.name = f"faster-whisper:{model}@{device}"

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        parts = []
        for seg in segments:
            # Whisper invents text on near-silent audio; drop those segments.
            if seg.no_speech_prob > 0.8 and seg.avg_logprob < -1.0:
                continue
            parts.append(seg.text.strip())
        return " ".join(p for p in parts if p).strip()


class MockSTT:
    """Returns a fixed sentence; lets the pipeline run without a model."""

    name = "mock"

    def __init__(self, text: str = "안녕하세요, 테스트 중입니다.") -> None:
        self.text = text

    def transcribe(self, audio: np.ndarray) -> str:
        return self.text


def create_stt(cfg):
    if cfg.stt_provider == "mock":
        return MockSTT()
    return WhisperSTT(cfg.stt_model, cfg.stt_language)
