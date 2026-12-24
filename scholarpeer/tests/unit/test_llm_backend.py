"""Unit tests for both model backends, with a fake client and a fake SDK (no network)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml
from anthropic import APIError

from scholarpeer.config import Settings
from scholarpeer.llm import LLMError, anthropic_api, base, get_backend, map_model_alias
from scholarpeer.llm.anthropic_api import AnthropicBackend
from scholarpeer.llm.claude_code import ClaudeCodeBackend

CURRENT_MODELS = {
    "leader_model": "claude-opus-5-6",
    "specialist_model": "claude-sonnet-5-6",
    "formatter_model": "claude-haiku-5-5",
}


class _FakeMessages:
    def __init__(self, content: list, stop_reason: str = "end_turn") -> None:
        self.calls: list[dict] = []
        self._content = content
        self._stop_reason = stop_reason

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=self._content, stop_reason=self._stop_reason)


def _backend(content: list, stop_reason: str = "end_turn") -> tuple[AnthropicBackend, _FakeMessages]:
    backend = AnthropicBackend(api_key="sk-ant-test")
    fake = _FakeMessages(content, stop_reason)
    backend._client = SimpleNamespace(messages=fake)  # type: ignore[assignment]
    return backend, fake


def _thinking() -> SimpleNamespace:
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _call(backend: AnthropicBackend, max_tokens: int = 2048) -> str:
    return backend.complete(
        system="You are a reviewer.",
        user="Review this.",
        model="claude-sonnet-5-6",
        max_tokens=max_tokens,
    )


@pytest.mark.unit
def test_request_sends_no_sampling_params_or_prefill():
    backend, fake = _backend([_text("ok")])
    _call(backend)
    kwargs = fake.calls[0]
    assert set(kwargs) <= {"model", "max_tokens", "system", "messages"}
    assert kwargs["messages"][-1]["role"] == "user"


@pytest.mark.unit
def test_max_tokens_leaves_room_for_adaptive_thinking():
    backend, fake = _backend([_text("ok")])
    _call(backend, max_tokens=1024)
    assert fake.calls[0]["max_tokens"] >= 16_000


@pytest.mark.unit
def test_text_is_read_by_block_type_after_thinking():
    backend, _ = _backend([_thinking(), _text("[]")])
    assert _call(backend) == "[]"


class _RecordingLog:
    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict]] = []

    def warning(self, event: str, **kw) -> None:
        self.warnings.append((event, kw))


@pytest.mark.unit
@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_response_without_text_is_logged_with_stop_reason(stop_reason, monkeypatch):
    recorder = _RecordingLog()
    monkeypatch.setattr(anthropic_api, "log", recorder)
    backend, _ = _backend([_thinking()], stop_reason=stop_reason)
    assert _call(backend) == ""
    assert recorder.warnings
    assert recorder.warnings[0][1]["stop_reason"] == stop_reason


@pytest.mark.unit
@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens", "model_context_window_exceeded"])
def test_cut_or_refused_answer_is_no_answer(stop_reason):
    backend, _ = _backend([_thinking(), _text("## Summary\n\nThe pap")], stop_reason)
    assert _call(backend) == ""


class _ConnectionLostError(APIError):
    def __init__(self) -> None:
        Exception.__init__(self, "connection lost")


@pytest.mark.unit
def test_api_failure_is_an_llm_error(monkeypatch):
    def fail(**_):
        raise _ConnectionLostError

    backend, fake = _backend([])
    monkeypatch.setattr(fake, "create", fail)
    with pytest.raises(LLMError, match="connection lost"):
        _call(backend)


@pytest.mark.unit
def test_default_models_are_current(monkeypatch):
    for var in ("SP_LEADER_MODEL", "SP_SPECIALIST_MODEL", "SP_FORMATTER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(_env_file=None)
    yaml_models = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "config" / "default.yaml").read_text(
            encoding="utf-8"
        )
    )["models"]
    for field, model in CURRENT_MODELS.items():
        assert getattr(settings, field) == model
        assert yaml_models[field] == model


@pytest.mark.unit
def test_current_model_ids_map_to_claude_code_aliases():
    assert map_model_alias("claude-opus-5-6") == "opus"
    assert map_model_alias("claude-sonnet-5-6") == "sonnet"
    assert map_model_alias("claude-haiku-5-5") == "haiku"


@pytest.fixture
def claude_code(monkeypatch):
    """Replace ``claude_agent_sdk``. ``sdk.messages`` is what the program answers."""
    sdk = ModuleType("claude_agent_sdk")
    for name in ("AssistantMessage", "ResultMessage", "TextBlock"):
        setattr(sdk, name, type(name, (SimpleNamespace,), {}))
    sdk.ResultMessage.stop_reason = None  # the default of the SDK
    sdk.ClaudeAgentOptions = SimpleNamespace

    async def query(*, prompt, options):
        sdk.options = options
        for item in sdk.messages:
            yield item

    sdk.query = query
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", sdk)
    return sdk


@pytest.mark.unit
def test_claude_code_answers_without_tools(claude_code):
    text = claude_code.AssistantMessage(content=[claude_code.TextBlock(text=" answer ")])
    done = claude_code.ResultMessage(is_error=False, subtype="success", result="answer")
    claude_code.messages = [text, done]
    assert _call(ClaudeCodeBackend()) == "answer"
    assert claude_code.options.tools == []
    assert claude_code.options.model == "sonnet"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stop_reason", "answer"), [("end_turn", "The pap"), ("refusal", ""), ("max_tokens", "")]
)
def test_claude_code_cut_or_refused_answer_is_no_answer(claude_code, stop_reason, answer):
    text = claude_code.AssistantMessage(content=[claude_code.TextBlock(text="The pap")])
    done = claude_code.ResultMessage(
        is_error=False, subtype="success", result="The pap", stop_reason=stop_reason
    )
    claude_code.messages = [text, done]
    assert _call(ClaudeCodeBackend()) == answer


@pytest.mark.unit
def test_claude_code_error_message_is_no_answer(claude_code):
    text = claude_code.AssistantMessage(content=[claude_code.TextBlock(text="Limit reached")])
    done = claude_code.ResultMessage(is_error=True, subtype="success", result="Limit reached")
    claude_code.messages = [text, done]
    with pytest.raises(LLMError, match="Limit reached"):
        _call(ClaudeCodeBackend())


@pytest.mark.unit
def test_backend_can_be_chosen_in_the_env_file(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("SP_LLM_BACKEND=anthropic\n", encoding="utf-8")
    monkeypatch.delenv("SP_LLM_BACKEND", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY not set"):
        Settings(_env_file=env_file).assert_api_keys()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    settings = Settings(_env_file=env_file)
    settings.assert_api_keys()
    monkeypatch.setattr(base, "get_settings", lambda: settings)
    monkeypatch.setattr(base, "_CACHED", None)
    assert get_backend().name == "anthropic"
