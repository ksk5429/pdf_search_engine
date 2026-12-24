"""Unit test for ``scholarpeer status`` with the embedded Qdrant."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from scholarpeer.cli import app
from scholarpeer.config import reset_settings_cache


@pytest.mark.unit
def test_embedded_qdrant_counts_as_reachable(monkeypatch, tmp_path):
    monkeypatch.setattr("scholarpeer.ingest.grobid.GrobidClient.is_alive", lambda self: False)
    monkeypatch.setenv("SP_QDRANT_URL", f"file://{tmp_path.as_posix()}/qdrant")
    reset_settings_cache()
    try:
        result = CliRunner().invoke(app, ["status"])
    finally:
        reset_settings_cache()
    assert result.exit_code == 0, result.exception
    assert json.loads(result.output)["qdrant"] == {"ok": True, "collections": []}
