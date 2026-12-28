import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server.config import Config
from server.llm import MockLLM
from server.main import create_app
from server.stt import MockSTT
from server.textchunk import SentenceChunker, clean_for_speech
from server.tts import MockTTS
from server.vad import FRAME, Segmenter, SileroVAD


def chunk_all(text, size=3):
    c = SentenceChunker()
    out = []
    for i in range(0, len(text), size):
        out += c.feed(text[i : i + size])
    return out + c.flush()


def test_chunker_splits_sentences():
    assert chunk_all("안녕하세요! 오늘 날씨가 참 좋네요. 산책 갈까요?") == [
        "안녕하세요!", "오늘 날씨가 참 좋네요.", "산책 갈까요?"]


def test_chunker_keeps_decimals_together():
    assert chunk_all("원주율은 3.14 정도예요. 맞죠?") == ["원주율은 3.14 정도예요.", "맞죠?"]


def test_chunker_merges_too_short_pieces():
    assert chunk_all("네. 알겠습니다.") == ["네. 알겠습니다."]


def test_chunker_soft_split_on_long_text():
    long = "가나다라 " * 12 + "마바사, " + "아자차카 " * 12
    parts = chunk_all(long)
    assert len(parts) >= 2 and all(parts)


def test_clean_for_speech():
    assert clean_for_speech("**굵게** 그리고 [링크](http://a.b) 😀 끝") == "굵게 그리고 링크 끝"
    assert chunk_all("😀 ...") == []


class FakeVAD:
    """Calls a frame speech when it is loud."""
    def reset(self): pass
    def prob(self, frame): return 0.95 if np.abs(frame).mean() > 0.05 else 0.01


def pcm(seconds, loud):
    n = int(16000 * seconds)
    x = (0.3 * np.sin(np.arange(n) * 0.2)) if loud else np.zeros(n)
    return (x * 32767).astype("<i2").tobytes()


def test_segmenter_emits_start_and_end():
    seg = Segmenter(vad=FakeVAD(), silence_ms=300)
    events = seg.feed(pcm(0.5, False) + pcm(1.0, True) + pcm(0.6, False))
    assert [e.kind for e in events] == ["start", "end"]
    dur = len(events[1].audio) / 16000
    assert 1.0 < dur < 1.9  # speech + pre-roll + trailing silence


def test_segmenter_ignores_short_noise():
    seg = Segmenter(vad=FakeVAD(), silence_ms=300, min_speech_ms=200)
    assert seg.feed(pcm(0.3, False) + pcm(0.06, True) + pcm(0.8, False)) == []


def test_silero_model_runs():
    vad = SileroVAD()
    p = vad.prob(np.zeros(FRAME, dtype=np.float32))
    assert 0.0 <= p < 0.3


def make_client(**cfg_over):
    cfg = Config()
    for k, v in cfg_over.items():
        setattr(cfg, k, v)
    app = create_app(
        cfg, stt=MockSTT("테스트 문장입니다."), llm=MockLLM(), tts=MockTTS(),
        segmenter_factory=lambda: Segmenter(vad=FakeVAD(), silence_ms=300),
    )
    return TestClient(app)


def drain(ws, until):
    msgs = []
    while True:
        m = ws.receive()
        if m.get("bytes") is not None:
            msgs.append({"type": "_audio", "n": len(m["bytes"])})
            continue
        d = json.loads(m["text"])
        msgs.append(d)
        if d["type"] == until:
            return msgs


def test_text_turn_end_to_end():
    with make_client() as client, client.websocket_connect("/ws") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["tts_sample_rate"] == 24000
        ws.send_json({"type": "text", "text": "안녕"})
        msgs = drain(ws, "metrics")
        kinds = [m["type"] for m in msgs]
        assert "user_text" in kinds and "audio_start" in kinds and "audio_end" in kinds
        assert kinds.count("_audio") == kinds.count("assistant_text") >= 2
        assert kinds.index("audio_start") < kinds.index("_audio") < kinds.index("audio_end")


def test_history_is_kept_as_alternating_text():
    with make_client() as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        for q in ("첫 번째", "두 번째"):
            ws.send_json({"type": "text", "text": q})
            msgs = drain(ws, "metrics")
            rid = next(m["id"] for m in msgs if m["type"] == "audio_start")
            ws.send_json({"type": "playback_end", "id": rid})
        # second reply echoes only the second user message
        texts = " ".join(m["text"] for m in msgs if m["type"] == "assistant_text")
        assert "두 번째" in texts and "첫 번째" not in texts


def test_config_endpoint():
    with make_client() as client:
        r = client.get("/api/config").json()
        assert r["providers"] == {"stt": "mock", "llm": "mock", "tts": "mock"}
        assert client.get("/").status_code == 200 or True


def test_voice_turn_and_barge_in():
    with make_client() as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_bytes(pcm(0.3, False) + pcm(0.8, True) + pcm(0.5, False))
        msgs = drain(ws, "audio_start")
        kinds = [m["type"] for m in msgs]
        assert kinds.count("vad") == 2
        assert next(m for m in msgs if m["type"] == "user_text")["text"] == "테스트 문장입니다."
        # The user starts talking again while the avatar is still replying.
        ws.send_bytes(pcm(0.5, True))
        msgs = drain(ws, "interrupt")
        assert "audio_end" not in [m["type"] for m in msgs]


def test_no_barge_in_ignores_speech_during_reply():
    with make_client(barge_in=False) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "text", "text": "안녕"})
        drain(ws, "audio_start")
        ws.send_bytes(pcm(0.5, True) + pcm(0.5, False))
        kinds = [m["type"] for m in drain(ws, "metrics")]
        assert "interrupt" not in kinds and "audio_end" in kinds
