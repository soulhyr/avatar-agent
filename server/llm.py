"""LLM providers. `stream_reply` yields text deltas for one assistant turn."""
from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

log = logging.getLogger("avatar.llm")

REFUSAL_LINE = "죄송해요, 그 내용은 제가 도와드리기 어려워요. 다른 이야기를 해 볼까요?"


class LLMError(Exception):
    """An error with a message that is safe to show (and speak) to the user."""


class ClaudeLLM:
    def __init__(self, cfg) -> None:
        import anthropic

        self._anthropic = anthropic
        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = anthropic.AsyncAnthropic()
        self.model = cfg.claude_model
        self.effort = cfg.claude_effort
        self.max_tokens = cfg.claude_max_tokens
        self.system = cfg.persona
        # Claude Haiku has no server-side refusal fallback.
        self.fallbacks = cfg.claude_fallbacks != "off" and "haiku" not in self.model
        self.name = f"claude:{self.model}"

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        a = self._anthropic
        params = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=messages,
            output_config={"effort": self.effort},
            # Caches the growing conversation prefix once it is long enough.
            cache_control={"type": "ephemeral"},
        )
        if self.fallbacks:
            params["betas"] = ["server-side-fallback-2026-07-01"]
            params["fallbacks"] = "default"
        try:
            async with self.client.beta.messages.stream(**params) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
            if final.stop_reason == "refusal":
                yield " " + REFUSAL_LINE
            elif final.stop_reason == "max_tokens":
                log.warning("reply hit max_tokens (%s)", self.max_tokens)
            u = final.usage
            log.info(
                "claude usage: in=%s cache_read=%s out=%s stop=%s",
                u.input_tokens, getattr(u, "cache_read_input_tokens", None), u.output_tokens, final.stop_reason,
            )
        except a.AuthenticationError as e:
            raise LLMError("Claude API 인증에 실패했어요. API 키를 확인해 주세요.") from e
        except a.PermissionDeniedError as e:
            raise LLMError("이 API 키로는 해당 모델을 쓸 수 없어요.") from e
        except a.NotFoundError as e:
            raise LLMError(f"모델 {self.model} 을 찾을 수 없어요. CLAUDE_MODEL 값을 확인해 주세요.") from e
        except a.RateLimitError as e:
            raise LLMError("요청이 너무 많아요. 잠시 뒤에 다시 말씀해 주세요.") from e
        except a.APIStatusError as e:
            log.error("claude api error %s: %s", e.status_code, e.message)
            raise LLMError(f"Claude API 오류가 났어요. ({e.status_code})") from e
        except a.APIConnectionError as e:
            raise LLMError("Claude API 에 연결하지 못했어요. 네트워크를 확인해 주세요.") from e
        except a.AnthropicError as e:
            # e.g. no credentials configured at all
            raise LLMError("Claude API 설정에 문제가 있어요. API 키가 설정됐는지 확인해 주세요.") from e


class MockLLM:
    """Echoes the user; lets the pipeline run without an API key."""

    name = "mock"

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[str]:
        last = messages[-1]["content"]
        reply = f"데모 모드예요. 방금 이렇게 말씀하셨어요. {last} 이제 실제 모델을 연결하면 제가 제대로 대답할게요."
        for i in range(0, len(reply), 4):
            await asyncio.sleep(0.02)
            yield reply[i : i + 4]


def create_llm(cfg):
    if cfg.llm_provider == "mock":
        return MockLLM()
    return ClaudeLLM(cfg)
