"""Base class for MARG-style specialist agents.

A specialist is a small, context-scoped reviewer agent that takes:
  - a focused target-paper excerpt (its ``focus``)
  - a curated set of retrieved passages
  - a shared retrieval log (for grounding)

and returns a list of ``ReviewerComment`` objects.
"""

from __future__ import annotations

import abc
import json
from dataclasses import dataclass

from scholarpeer.config import get_settings
from scholarpeer.llm import LLMBackend, get_backend
from scholarpeer.logging import get_logger
from scholarpeer.schemas.paper import Paper
from scholarpeer.schemas.retrieval import RetrievalLog
from scholarpeer.schemas.review import ReviewerComment, ReviewSeverity, SpecialistRole

log = get_logger(__name__)


@dataclass(frozen=True)
class SpecialistInput:
    target: Paper
    focus: str  # the paper section or excerpt this specialist should zero in on
    retrieval_log: RetrievalLog


# A model does not always keep to the format. Small slips must not cost the comment.


def _text(value: object) -> str | None:
    return None if value is None else str(value)


def _citations(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    return tuple(str(key) for key in value or () if key)


def _severity(value: object) -> ReviewSeverity:
    word = str(value or "minor").strip().lower()
    try:
        return ReviewSeverity(word)
    except ValueError:  # "fatal", "moderate": rather too serious than lost
        log.warning("specialist.unknown_severity", severity=word)
        return ReviewSeverity.MAJOR


def _confidence(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):  # missing, or a word like "high"
        return 0.7
    return number if 0.0 <= number <= 1.0 else 0.7


class BaseSpecialist(abc.ABC):
    """Abstract base. Subclasses fix the role and supply a prompt template."""

    role: SpecialistRole

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int = 2048,
        backend: LLMBackend | None = None,
    ) -> None:
        settings = get_settings()
        self._model = model or settings.specialist_model
        self._max_tokens = max_tokens
        self._backend = backend or get_backend()

    @abc.abstractmethod
    def system_prompt(self) -> str:
        """Role-specific system prompt (MARG-style instructions)."""

    @abc.abstractmethod
    def user_prompt(self, inp: SpecialistInput) -> str:
        """Role-specific user prompt built from the target paper + retrieved passages."""

    def review(self, inp: SpecialistInput) -> list[ReviewerComment]:
        log.info("specialist.review", role=self.role.value, paper=inp.target.paper_id)
        raw = self._backend.complete(
            system=self.system_prompt(),
            user=self.user_prompt(inp),
            model=self._model,
            max_tokens=self._max_tokens,
        )
        return self._parse(raw)

    def _parse(self, raw: str) -> list[ReviewerComment]:
        """Parse the structured JSON block the specialist returns. Resilient to prose."""
        try:
            start = raw.index("[")
            end = raw.rindex("]") + 1
            data = json.loads(raw[start:end])
        except (ValueError, json.JSONDecodeError) as exc:
            log.warning("specialist.parse_failed", role=self.role.value, error=str(exc))
            return []

        comments: list[ReviewerComment] = []
        for item in data:
            try:
                comments.append(
                    ReviewerComment(
                        role=self.role,
                        severity=_severity(item.get("severity")),
                        section_ref=_text(item.get("section_ref")),
                        comment=item["comment"],
                        evidence_citations=_citations(item.get("evidence_citations")),
                        confidence=_confidence(item.get("confidence")),
                    )
                )
            except Exception as exc:  # noqa: BLE001 — one bad item must not kill the rest
                log.warning("specialist.bad_comment", error=str(exc), item=item)
        return comments
