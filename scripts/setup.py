#!/usr/bin/env python3
"""One-time setup: sample avatar, local speech models, .env.

    python scripts/setup.py                 # default avatar + models
    python scripts/setup.py --avatar vroid  # another sample avatar
    python scripts/setup.py --test-claude   # also send one short request to Claude
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

AVATAR_BASE = "https://raw.githubusercontent.com/met4citizen/TalkingHead/main/avatars/"
AVATARS = {
    "mpfb": {
        "license": "CC0 (제한 없음)",
        "options": {"body": "F", "avatarMood": "neutral"},
    },
    "vroid": {
        "license": "VRoid Studio 제작, 비상업적 용도",
        "options": {"body": "F", "avatarMood": "neutral",
                    "baseline": {"headRotateX": -0.1, "eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}},
    },
    "brunette": {
        "license": "Ready Player Me 제작, CC BY-NC 4.0 (비상업적 용도)",
        "options": {"body": "F", "avatarMood": "neutral"},
    },
}


def step(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def download_avatar(name: str) -> None:
    info = AVATARS[name]
    dest = ROOT / "web" / "avatars" / f"{name}.glb"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"이미 있음: {dest.relative_to(ROOT)}")
        dest.touch()  # the newest avatar is the one the app shows
    else:
        step(f"샘플 아바타 '{name}' 내려받는 중 (라이선스: {info['license']})")
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(AVATAR_BASE + f"{name}.glb") as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dest)
        print(f"저장: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
    dest.with_suffix(".json").write_text(json.dumps(info["options"], indent=2), encoding="utf-8")


def ensure_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        shutil.copy(ROOT / ".env.example", env)
        print("만듦: .env (.env.example 복사본)")


def load_models() -> None:
    from server.config import Config
    from server.stt import WhisperSTT
    from server.tts import SupertonicTTS

    cfg = Config()
    step("음성 인식 모델(faster-whisper) 준비 중. 처음에는 내려받느라 몇 분 걸릴 수 있습니다")
    stt = WhisperSTT(cfg.stt_model, cfg.stt_language)
    print(f"준비됨: {stt.name}")

    step("음성 합성 모델(Supertonic) 준비 중")
    tts = SupertonicTTS(cfg.tts_voice, cfg.tts_language, cfg.tts_speed, cfg.tts_steps)
    sentence = "안녕하세요, 만나서 반가워요."
    tts.synthesize(sentence)  # warm-up
    t = time.monotonic()
    pcm = tts.synthesize(sentence)
    took = time.monotonic() - t
    seconds = len(pcm) / 2 / tts.sample_rate
    print(f"준비됨: {tts.name}. {seconds:.1f}초 분량을 {took:.2f}초에 합성")

    step("합성한 음성을 다시 인식해 확인")
    import numpy as np

    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    idx = np.arange(0, len(audio), tts.sample_rate / 16000)
    audio16 = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    t = time.monotonic()
    heard = stt.transcribe(audio16)
    print(f"인식 결과: {heard!r} ({time.monotonic() - t:.2f}초)")


def test_claude() -> None:
    import asyncio

    from server.config import Config
    from server.llm import ClaudeLLM, LLMError

    cfg = Config()
    step(f"Claude API 확인 ({cfg.claude_model}, effort={cfg.claude_effort}). 소량의 요금이 듭니다")

    async def run() -> None:
        llm = ClaudeLLM(cfg)
        t = time.monotonic()
        first = None
        text = ""
        async for delta in llm.stream_reply([{"role": "user", "content": "안녕! 한 문장으로 인사해 줘."}]):
            first = first or time.monotonic() - t
            text += delta
        print(f"응답: {text.strip()}\n첫 글자까지 {first:.2f}초, 전체 {time.monotonic() - t:.2f}초")

    try:
        asyncio.run(run())
    except LLMError as e:
        print(f"실패: {e}")
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avatar", choices=sorted(AVATARS), default="mpfb")
    ap.add_argument("--skip-models", action="store_true", help="음성 모델 내려받기를 건너뜀")
    ap.add_argument("--test-claude", action="store_true", help="Claude API 로 짧은 요청을 보내 확인")
    args = ap.parse_args()

    ensure_env()
    download_avatar(args.avatar)
    if not args.skip_models:
        load_models()
    if args.test_claude:
        test_claude()
    step("완료. 이제 'python -m server' 로 실행하고 Chrome 에서 http://127.0.0.1:8000 을 여세요")


if __name__ == "__main__":
    main()
