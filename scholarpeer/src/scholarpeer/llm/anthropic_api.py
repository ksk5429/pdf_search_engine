"""Direct Anthropic API backend (paid per token)."""

from __future__ import annotations

from anthropic import Anthropic, APIError

from scholarpeer.llm.base import LLMError
from scholarpeer.logging import get_logger

log = get_logger(__name__)

# Current Claude models think adaptively and the thinking counts toward
# ``max_tokens``; a small limit can stop the reply before any text. Caller limits
# are raised to at least this floor (billing counts only the tokens used).
# 16k stays below the SDK's non-streaming cap.
_MIN_MAX_TOKENS = 16_000


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, api_key: str) -> None:
        if not api_key or api_key.endswith("REPLACE_ME"):
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Put a real key in scholarpeer/.env "
                "or switch to the Claude Code backend (SP_LLM_BACKEND=claude_code)."
            )
        self._client = Anthropic(api_key=api_key)

    def complete(
        self,
        *,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
    ) -> str:
        # No temperature/top_p/top_k and no assistant prefill: current models reject them.
        try:
            resp = self._client.messages.create(
                model=model,
                max_tokens=max(max_tokens, _MIN_MAX_TOKENS),
                system=system,
                messages=[{"role": "user", "content": user}],
            )
        except APIError as exc:
            raise LLMError(f"Anthropic API call failed: {exc}") from exc
        text = "".join(b.text for b in resp.content if b.type == "text")
        if resp.stop_reason in ("refusal", "max_tokens"):
            text = ""  # The part written before the stop must not pass for a whole answer.
        if not text:
            # Same contract as the Claude Code backend: callers treat "" as no output.
            log.warning("anthropic.empty_response", model=model, stop_reason=resp.stop_reason)
        return text
