"""One conversation: mic audio in, transcripts and synthesized speech out."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from .llm import LLMError
from .textchunk import SentenceChunker
from .vad import Segmenter

log = logging.getLogger("avatar.session")

# Models are not guaranteed thread-safe, so each gets a single worker thread.
_stt_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
_tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")


class Session:
    def __init__(self, ws, cfg, stt, llm, tts, segmenter: Segmenter | None = None) -> None:
        self.ws = ws
        self.cfg = cfg
        self.stt, self.llm, self.tts = stt, llm, tts
        self.segmenter = segmenter or Segmenter(threshold=cfg.vad_threshold, silence_ms=cfg.vad_silence_ms)
        self.history: list[dict] = []
        self._send_lock = asyncio.Lock()
        self._turn: asyncio.Task | None = None
        self._response_id = 0
        self._client_playing = False
        self._ignore_utterance = False

    # ---- outbound -------------------------------------------------------
    async def send(self, **msg) -> None:
        async with self._send_lock:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def send_audio(self, pcm: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(pcm)

    # ---- inbound --------------------------------------------------------
    async def start(self) -> None:
        await self.send(
            type="ready",
            tts_sample_rate=self.tts.sample_rate,
            barge_in=self.cfg.barge_in,
            providers={"stt": self.stt.name, "llm": self.llm.name, "tts": self.tts.name},
        )
        await self.send(type="state", value="listening")

    async def on_audio(self, pcm16: bytes) -> None:
        for ev in self.segmenter.feed(pcm16):
            if ev.kind == "start":
                await self._on_speech_start()
            else:
                await self._on_speech_end(ev.audio)

    async def on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "text":
            text = str(msg.get("text", "")).strip()
            if text:
                await self._cancel_turn(interrupt_client=True)
                self._turn = asyncio.create_task(self._run_turn(text=text))
        elif kind == "playback_end":
            # A pause between sentences can end playback early; the client reports
            # again once the whole reply has played, so only that one counts.
            if msg.get("id") == self._response_id and not self._busy:
                self._client_playing = False
                await self.send(type="state", value="listening")
        elif kind == "interrupt":
            await self._cancel_turn(interrupt_client=True)
            await self.send(type="state", value="listening")
        elif kind == "reset":
            await self._cancel_turn(interrupt_client=True)
            self.history.clear()
            await self.send(type="state", value="listening")

    async def close(self) -> None:
        await self._cancel_turn(interrupt_client=False)

    # ---- turn handling --------------------------------------------------
    @property
    def _busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    async def _on_speech_start(self) -> None:
        if self._busy or self._client_playing:
            if not self.cfg.barge_in:
                self._ignore_utterance = True
                return
            await self._cancel_turn(interrupt_client=True)
        await self.send(type="vad", speaking=True)

    async def _on_speech_end(self, audio) -> None:
        if self._ignore_utterance:
            self._ignore_utterance = False
            return
        await self.send(type="vad", speaking=False)
        await self._cancel_turn(interrupt_client=True)
        self._turn = asyncio.create_task(self._run_turn(audio=audio))

    async def _cancel_turn(self, interrupt_client: bool) -> None:
        was_active = self._busy or self._client_playing
        if self._busy:
            self._turn.cancel()
            try:
                await self._turn
            except (asyncio.CancelledError, Exception):
                pass
        self._turn = None
        self._client_playing = False
        if interrupt_client and was_active:
            await self.send(type="interrupt")

    async def _run_turn(self, audio=None, text: str | None = None) -> None:
        try:
            await self._turn_body(audio, text)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("turn failed")
            await self.send(type="error", message="처리 중 오류가 났어요. 서버 로그를 확인해 주세요.")
            await self.send(type="state", value="listening")

    async def _turn_body(self, audio, text) -> None:
        loop = asyncio.get_running_loop()
        t0 = time.monotonic()
        metrics: dict = {}
        await self.send(type="state", value="thinking")

        if text is None:
            text = await loop.run_in_executor(_stt_pool, self.stt.transcribe, audio)
            metrics["stt_ms"] = round((time.monotonic() - t0) * 1000)
            if not text:
                await self.send(type="state", value="listening")
                return
        await self.send(type="user_text", text=text)
        self._append("user", text)

        self._response_id += 1
        rid = self._response_id
        sentences: asyncio.Queue[str | None] = asyncio.Queue()
        spoken: list[str] = []
        first_audio = True

        async def speak() -> None:
            nonlocal first_audio
            while True:
                sentence = await sentences.get()
                if sentence is None:
                    return
                pcm = await loop.run_in_executor(_tts_pool, self.tts.synthesize, sentence)
                if first_audio:
                    first_audio = False
                    metrics["first_audio_ms"] = round((time.monotonic() - t0) * 1000)
                    self._client_playing = True
                    await self.send(type="audio_start", id=rid)
                    await self.send(type="state", value="speaking")
                await self.send(type="assistant_text", text=sentence)
                await self.send_audio(pcm)
                spoken.append(sentence)

        speaker = asyncio.create_task(speak())
        chunker = SentenceChunker()
        error: str | None = None
        try:
            t_llm = time.monotonic()
            got_first = False
            try:
                async for delta in self.llm.stream_reply(list(self.history)):
                    if not got_first:
                        got_first = True
                        metrics["llm_first_ms"] = round((time.monotonic() - t_llm) * 1000)
                    for s in chunker.feed(delta):
                        sentences.put_nowait(s)
            except LLMError as e:
                error = str(e)
            for s in chunker.flush():
                sentences.put_nowait(s)
            if error:
                sentences.put_nowait(error)
            sentences.put_nowait(None)
            await speaker
        finally:
            if not speaker.done():
                speaker.cancel()
            # Remember only what was actually sent to the user, even when interrupted.
            if spoken and not error:
                self._append("assistant", " ".join(spoken))

        if error:
            await self.send(type="error", message=error)
        if first_audio:  # nothing was spoken
            await self.send(type="state", value="listening")
        else:
            await self.send(type="audio_end", id=rid)
        await self.send(type="metrics", **metrics)

    def _append(self, role: str, text: str) -> None:
        if self.history and self.history[-1]["role"] == role:
            self.history[-1]["content"] += "\n" + text
        else:
            self.history.append({"role": role, "content": text})
        limit = self.cfg.max_history_turns
        if len(self.history) > limit:
            self.history = self.history[-limit:]
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)
