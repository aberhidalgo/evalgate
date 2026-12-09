from __future__ import annotations

from typing import Optional, Protocol

from ..schemas import TargetResponse


class Target(Protocol):
    """Any system under test. Implement `answer` and `describe` to plug in your own chatbot."""

    def answer(self, question: str, *, seed: Optional[int] = None) -> TargetResponse: ...

    def describe(self) -> dict: ...
