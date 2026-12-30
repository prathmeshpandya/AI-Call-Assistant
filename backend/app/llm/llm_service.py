"""OpenAI-compatible streaming chat client (llama.cpp `llama-server`, or any compatible server).

Cancellation: the generator holds an open HTTP stream; when the consuming asyncio task is cancelled
the `async with` exits and closes the connection, and llama-server stops generating for that request.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.config import Settings
from app.errors import LLMError, LLMUnavailableError
from app.llm.llm_base import ChatMessage, LLMClient, LLMHealth

log = logging.getLogger(__name__)


class OpenAICompatibleLLM(LLMClient):
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._s = settings
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}
        self._client = httpx.AsyncClient(
            base_url=settings.llm_base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.llm_total_timeout_s, connect=settings.llm_connect_timeout_s),
            transport=transport,
        )

    async def health(self) -> LLMHealth:
        try:
            resp = await self._client.get("/models", timeout=self._s.llm_connect_timeout_s)
            resp.raise_for_status()
            ids = [m.get("id", "") for m in resp.json().get("data", [])]
            return LLMHealth(ok=True, model=self._s.llm_model, detail=f"server models: {', '.join(ids) or 'n/a'}")
        except httpx.HTTPError as exc:
            return LLMHealth(
                ok=False,
                model=self._s.llm_model,
                detail=f"LLM server not reachable at {self._s.llm_base_url} ({type(exc).__name__}). "
                "Start it with scripts\\start-llm.ps1",
            )

    async def stream_chat(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        payload = {
            "model": self._s.llm_model,
            "messages": [m.as_dict() for m in messages],
            "stream": True,
            "temperature": self._s.llm_temperature,
            "top_p": self._s.llm_top_p,
            "max_tokens": self._s.llm_max_tokens,
        }
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"LLM server returned HTTP {resp.status_code}: {body}")
                lines = resp.aiter_lines()
                first = True
                while True:
                    try:
                        if first:
                            # Bound the wait for the first token (model loading / overload).
                            line = await asyncio.wait_for(anext(lines), self._s.llm_first_token_timeout_s)
                        else:
                            line = await anext(lines)
                    except StopAsyncIteration:
                        return
                    except TimeoutError as exc:
                        raise LLMError("Timed out waiting for the first token from the LLM") from exc
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        log.warning("Skipping malformed SSE chunk", extra={"chunk": data[:120]})
                        continue
                    if "error" in chunk:
                        raise LLMError(f"LLM error: {chunk['error']}")
                    choices = chunk.get("choices") or []
                    delta = (choices[0].get("delta") or {}).get("content") if choices else None
                    if delta:
                        first = False
                        yield delta
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMUnavailableError(
                f"Cannot reach the LLM server at {self._s.llm_base_url}. Is llama-server running?"
            ) from exc
        except httpx.ReadTimeout as exc:
            raise LLMError("LLM server stopped responding (read timeout)") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


def create_llm_client(settings: Settings) -> LLMClient:
    return OpenAICompatibleLLM(settings)
