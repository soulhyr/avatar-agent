"""FastAPI app: serves the web UI and the conversation WebSocket."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from .config import ROOT, Config
from .llm import create_llm
from .session import Session
from .stt import create_stt
from .tts import create_tts

log = logging.getLogger("avatar")
WEB = ROOT / "web"


def find_avatar() -> dict | None:
    name = os.getenv("AVATAR_FILE", "").strip()
    folder = WEB / "avatars"
    # Without AVATAR_FILE, use the avatar that was set up most recently.
    files = sorted(folder.glob("*.glb"), key=lambda f: f.stat().st_mtime, reverse=True)
    chosen = folder / name if name and (folder / name).exists() else (files[0] if files else None)
    if chosen is None:
        return None
    options = {"body": "F", "avatarMood": "neutral"}
    sidecar = chosen.with_suffix(".json")  # optional per-avatar TalkingHead options
    if sidecar.exists():
        try:
            options.update(json.loads(sidecar.read_text(encoding="utf-8")))
        except ValueError:
            log.warning("ignoring invalid %s", sidecar.name)
    return {"url": f"avatars/{chosen.name}", "options": options}


def create_app(cfg: Config | None = None, stt=None, llm=None, tts=None, segmenter_factory=None) -> FastAPI:
    cfg = cfg or Config()
    state: dict = {"stt": stt, "llm": llm, "tts": tts}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        # Model loading is slow (and downloads on first run); keep the event loop free.
        if state["stt"] is None:
            state["stt"] = await loop.run_in_executor(None, create_stt, cfg)
        if state["tts"] is None:
            state["tts"] = await loop.run_in_executor(None, create_tts, cfg)
        if state["llm"] is None:
            state["llm"] = create_llm(cfg)
        log.info("ready: stt=%s llm=%s tts=%s", state["stt"].name, state["llm"].name, state["tts"].name)
        log.info("open http://%s:%s in Chrome", cfg.host, cfg.port)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/api/config")
    async def api_config():
        return {
            "avatar": find_avatar(),
            "tts_sample_rate": state["tts"].sample_rate,
            "providers": {k: getattr(v, "name", None) for k, v in state.items()},
        }

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        session = Session(
            ws, cfg, state["stt"], state["llm"], state["tts"],
            segmenter=segmenter_factory() if segmenter_factory else None,
        )
        try:
            await session.start()
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await session.on_audio(msg["bytes"])
                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        await session.on_message(data)
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
