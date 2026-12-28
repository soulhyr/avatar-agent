"""Runtime configuration, read from environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_PERSONA = (
    "당신은 화면 속 3D 아바타로 사용자와 음성으로 대화하는 친근한 한국어 대화 상대입니다.\n"
    "당신의 답변은 음성 합성으로 그대로 읽힙니다. 그래서 다음을 지킵니다.\n"
    "- 말하듯 자연스러운 한국어로, 보통 한두 문장, 길어도 서너 문장으로 답합니다.\n"
    "- 마크다운, 목록 기호, 이모지, 괄호 설명, URL 을 쓰지 않습니다. 소리 내어 읽을 수 있는 문장만 씁니다.\n"
    "- 숫자, 단위, 영어 약어는 듣기 편한 형태로 풀어 말합니다.\n"
    "- 사용자의 말은 음성 인식 결과라 오탈자나 잘못 들린 단어가 있을 수 있습니다. "
    "문맥으로 의도를 추측하고, 정말 알 수 없을 때만 짧게 되묻습니다.\n"
    "- 긴 설명이 필요한 질문이면 핵심만 먼저 말하고, 더 듣고 싶은지 물어봅니다."
)


def _bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v.strip() == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _str(name: str, default: str) -> str:
    v = os.getenv(name)
    return v.strip() if v and v.strip() else default


@dataclass
class Config:
    # providers: "local"/"claude" or "mock"
    stt_provider: str = field(default_factory=lambda: _str("STT_PROVIDER", "whisper"))
    llm_provider: str = field(default_factory=lambda: _str("LLM_PROVIDER", "claude"))
    tts_provider: str = field(default_factory=lambda: _str("TTS_PROVIDER", "supertonic"))

    claude_model: str = field(default_factory=lambda: _str("CLAUDE_MODEL", "claude-opus-5-6"))
    claude_effort: str = field(default_factory=lambda: _str("CLAUDE_EFFORT", "low"))
    claude_max_tokens: int = field(default_factory=lambda: int(_str("CLAUDE_MAX_TOKENS", "8000")))
    # "default" lets the API re-run a declined request on another model; "off" disables.
    claude_fallbacks: str = field(default_factory=lambda: _str("CLAUDE_FALLBACKS", "default"))
    persona: str = field(default_factory=lambda: _str("PERSONA", DEFAULT_PERSONA))
    max_history_turns: int = field(default_factory=lambda: int(_str("MAX_HISTORY_TURNS", "40")))

    stt_model: str = field(default_factory=lambda: _str("STT_MODEL", "auto"))
    stt_language: str = field(default_factory=lambda: _str("STT_LANGUAGE", "ko"))

    tts_voice: str = field(default_factory=lambda: _str("TTS_VOICE", "F1"))
    tts_language: str = field(default_factory=lambda: _str("TTS_LANGUAGE", "ko"))
    tts_speed: float = field(default_factory=lambda: float(_str("TTS_SPEED", "1.05")))
    tts_steps: int = field(default_factory=lambda: int(_str("TTS_STEPS", "5")))

    barge_in: bool = field(default_factory=lambda: _bool("BARGE_IN", True))
    vad_silence_ms: int = field(default_factory=lambda: int(_str("VAD_SILENCE_MS", "600")))
    vad_threshold: float = field(default_factory=lambda: float(_str("VAD_THRESHOLD", "0.5")))

    host: str = field(default_factory=lambda: _str("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(_str("PORT", "8000")))
