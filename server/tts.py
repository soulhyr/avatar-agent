"""Text-to-speech providers. All return mono PCM16 bytes at `sample_rate`."""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("avatar.tts")


def _to_pcm16(wav: np.ndarray) -> bytes:
    wav = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (wav * 32767.0).astype("<i2").tobytes()


class SupertonicTTS:
    """Local synthesis with Supertonic (ONNX Runtime, Korean supported)."""

    def __init__(self, voice: str = "F1", language: str = "ko", speed: float = 1.05, steps: int = 5) -> None:
        from supertonic import TTS

        log.info("loading supertonic (voice %s)", voice)
        self.tts = TTS(auto_download=True)
        self.style = self.tts.get_voice_style(voice)
        self.language = language or None
        self.speed = speed
        self.steps = steps
        self.sample_rate = int(self.tts.sample_rate)
        self.name = f"supertonic:{voice}"
        self.synthesize("안녕하세요.")  # the first synthesis is slow; do it before a user waits on it

    def synthesize(self, text: str) -> bytes:
        wav, _ = self.tts.synthesize(
            text,
            voice_style=self.style,
            total_steps=self.steps,
            speed=self.speed,
            lang=self.language,
        )
        return _to_pcm16(wav)


class MockTTS:
    """Vowel-like tones, one per character. Enough to drive playback and lip-sync."""

    name = "mock"
    sample_rate = 24000

    def synthesize(self, text: str) -> bytes:
        sr = self.sample_rate
        out = []
        for i, ch in enumerate(text):
            n = int(sr * 0.11)
            t = np.arange(n) / sr
            if ch.isspace():
                out.append(np.zeros(n // 2, dtype=np.float32))
                continue
            f0 = 170 + (ord(ch) % 7) * 12
            formant = 500 + (ord(ch) % 5) * 350
            tone = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(2 * np.pi * formant * t)
            env = np.sin(np.pi * np.arange(n) / n) ** 0.5
            out.append((0.5 * tone * env).astype(np.float32))
        return _to_pcm16(np.concatenate(out) if out else np.zeros(1, dtype=np.float32))


def create_tts(cfg):
    if cfg.tts_provider == "mock":
        return MockTTS()
    return SupertonicTTS(cfg.tts_voice, cfg.tts_language, cfg.tts_speed, cfg.tts_steps)
