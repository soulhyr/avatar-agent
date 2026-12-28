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
        auto = model == "auto"
        self.language = None if language in ("", "auto") else language
        attempts = [("cuda", "float16")] if has_gpu else []
        attempts.append(("cpu", "int8"))
        for device, compute in attempts:
            name = ("large-v3-turbo" if device == "cuda" else "small") if auto else model
            log.info("loading whisper model %s on %s (%s)", name, device, compute)
            try:
                self.model = WhisperModel(name, device=device, compute_type=compute)
                # A GPU without the CUDA/cuDNN libraries only fails at the first
                # inference, so run one now. This also warms the model up.
                self.transcribe(np.zeros(16000, dtype=np.float32))
            except Exception as e:
                if device == "cpu":
                    raise
                log.warning("GPU 로 음성 인식을 시작하지 못해 CPU 로 전환합니다: %s", e)
                continue
            self.name = f"faster-whisper:{name}@{device}"
            break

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
