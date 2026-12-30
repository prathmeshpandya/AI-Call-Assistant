"""Language-model interface. Any backend that can stream chat completions fits behind it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str

    def as_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMHealth:
    ok: bool
    model: str
    detail: str = ""


class LLMClient(ABC):
    @abstractmethod
    def stream_chat(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Yield text deltas. Cancelling the consuming task must abort the underlying request.

        Raises LLMUnavailableError when the server cannot be reached and LLMError for other failures.
        """

    @abstractmethod
    async def health(self) -> LLMHealth: ...

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        """Release network resources."""
