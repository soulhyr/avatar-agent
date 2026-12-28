"""Streaming voice activity detection (Silero VAD, ONNX) and utterance segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
FRAME = 512  # samples per VAD frame (32 ms)
_CONTEXT = 64
_MODEL_PATH = Path(__file__).parent / "assets" / "silero_vad.onnx"


class SileroVAD:
    """Stateful per-stream wrapper around the Silero ONNX model."""

    _session = None  # shared, the model itself is stateless

    def __init__(self) -> None:
        if SileroVAD._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3
            SileroVAD._session = ort.InferenceSession(
                str(_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 frame."""
        x = np.concatenate([self._context, frame.reshape(1, FRAME)], axis=1)
        out, self._state = SileroVAD._session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SAMPLE_RATE, dtype=np.int64)}
        )
        self._context = x[:, -_CONTEXT:]
        return float(out[0, 0])


@dataclass
class VadEvent:
    kind: str  # "start" | "end"
    audio: np.ndarray | None = None  # float32 mono 16 kHz, only for "end"


class Segmenter:
    """Turns a stream of PCM16 audio into speech-start / speech-end events."""

    def __init__(
        self,
        vad=None,
        threshold: float = 0.5,
        silence_ms: int = 600,
        min_speech_ms: int = 200,
        pre_roll_ms: int = 320,
        max_utterance_s: float = 30.0,
    ) -> None:
        self.vad = vad or SileroVAD()
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.05)
        self.silence_frames = max(1, round(silence_ms / 32))
        self.min_speech_frames = max(1, round(min_speech_ms / 32))
        self.pre_roll_frames = max(1, round(pre_roll_ms / 32))
        self.max_frames = int(max_utterance_s * SAMPLE_RATE / FRAME)
        self._buf = np.zeros(0, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self._pre: list[np.ndarray] = []
        self._speech: list[np.ndarray] = []
        self._in_speech = False
        self._announced = False
        self._voiced_run = 0
        self._voiced_total = 0
        self._silence_run = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, pcm16: bytes) -> list[VadEvent]:
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, samples])
        events: list[VadEvent] = []
        while len(self._buf) >= FRAME:
            frame, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            events.extend(self._step(frame))
        return events

    def _step(self, frame: np.ndarray) -> list[VadEvent]:
        p = self.vad.prob(frame)
        events: list[VadEvent] = []
        if not self._in_speech:
            self._pre.append(frame)
            if len(self._pre) > self.pre_roll_frames:
                self._pre.pop(0)
            if p >= self.threshold:
                self._in_speech = True
                self._speech = list(self._pre)
                self._pre = []
                self._voiced_run = self._voiced_total = 1
                self._silence_run = 0
            return events

        self._speech.append(frame)
        if p >= self.threshold:
            self._voiced_run += 1
            self._voiced_total += 1
            self._silence_run = 0
        elif p < self.neg_threshold:
            self._silence_run += 1
            self._voiced_run = 0

        # Announce the start only once the speech has lasted long enough,
        # so clicks and coughs do not interrupt the avatar.
        if not self._announced and self._voiced_total >= self.min_speech_frames:
            self._announced = True
            events.append(VadEvent("start"))

        ended = self._silence_run >= self.silence_frames
        too_long = len(self._speech) >= self.max_frames
        if ended or too_long:
            if self._announced:
                events.append(VadEvent("end", np.concatenate(self._speech)))
            self._in_speech = False
            self._announced = False
            self._speech = []
            self._voiced_run = self._voiced_total = self._silence_run = 0
        return events
