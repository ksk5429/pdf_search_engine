"""Unit tests for the external OpenAlex client, with a fake HTTP client (no network)."""

from __future__ import annotations

import pytest

from scholarpeer.config import Settings, reset_settings_cache
from scholarpeer.retrieve import external


class _FakeResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"results": []}


class _FakeClient:
    calls: list[dict] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def get(self, url, params=None, headers=None):
        _FakeClient.calls.append({"params": params or {}, "headers": headers or {}})
        return _FakeResponse()


@pytest.fixture
def fake_http(monkeypatch):
    _FakeClient.calls = []
    monkeypatch.setattr(external.httpx, "Client", _FakeClient)
    yield _FakeClient.calls
    reset_settings_cache()


@pytest.mark.unit
def test_openalex_sends_api_key_and_no_email(fake_http, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "test-key")
    reset_settings_cache()
    external.OpenAlexClient().search("suction caisson", limit=5)
    params = fake_http[0]["params"]
    assert "mailto" not in params
    assert "api_key" not in params  # never in the URL, which httpx logs
    assert fake_http[0]["headers"]["Authorization"] == "Bearer test-key"


@pytest.mark.unit
def test_openalex_without_key_runs_keyless(fake_http, monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    reset_settings_cache()
    external.OpenAlexClient().search("suction caisson", limit=5)
    params = fake_http[0]["params"]
    assert "api_key" not in params
    assert "mailto" not in params
    assert "Authorization" not in fake_http[0]["headers"]


@pytest.mark.unit
def test_review_does_not_require_polite_email(monkeypatch):
    """No ScholarPeer client sends an e-mail any more, so none is required."""
    monkeypatch.delenv("POLITE_EMAIL", raising=False)
    monkeypatch.delenv("SP_LLM_BACKEND", raising=False)
    Settings(_env_file=None).assert_api_keys()
