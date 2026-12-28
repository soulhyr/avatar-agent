"""Split a streaming LLM reply into speakable sentences."""
from __future__ import annotations

import re

_END = re.compile(r"[.!?。！？…]+[\"'”’)\]]*(?:\s+|$)|\n+")
_SOFT = re.compile(r"[,;:，、]\s+")
_MARKDOWN = re.compile(r"[*_`#>~|]+")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U00002B00-\U00002BFF\uFE0F\u200D]"
)
_BULLET = re.compile(r"^\s*(?:[-•·]|\d+[.)])\s+", re.M)
_HAS_SPEECH = re.compile(r"[0-9A-Za-z\u00C0-\u024F\u0400-\u04FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7A3]")


def clean_for_speech(text: str) -> str:
    """Remove things a TTS engine would read badly."""
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("", text)
    text = _BULLET.sub("", text)
    text = _MARKDOWN.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceChunker:
    """Feed text deltas, get complete sentences back as soon as they close."""

    def __init__(self, min_chars: int = 6, soft_limit: int = 80) -> None:
        self.min_chars = min_chars
        self.soft_limit = soft_limit
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buf = self._buf[:cut], self._buf[cut:]
            piece = clean_for_speech(piece)
            if _HAS_SPEECH.search(piece):
                out.append(piece)
        return out

    def _find_cut(self) -> int | None:
        for m in _END.finditer(self._buf):
            # A sentence end at the very end of the buffer may still grow ("3." -> "3.5").
            if m.end() == len(self._buf) and not m.group().endswith(("\n", " ")):
                return None
            if len(self._buf[: m.end()].strip()) >= self.min_chars:
                return m.end()
        if len(self._buf) > self.soft_limit:
            last = None
            for m in _SOFT.finditer(self._buf):
                last = m.end()
            if last and last >= self.min_chars:
                return last
        return None

    def flush(self) -> list[str]:
        piece, self._buf = clean_for_speech(self._buf), ""
        return [piece] if _HAS_SPEECH.search(piece) else []
