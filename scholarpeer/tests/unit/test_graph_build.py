"""Unit tests for ``scholarpeer graph-build`` with a stand-in for the model."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from scholarpeer import config
from scholarpeer.cli import app
from scholarpeer.graph.store import GraphStore
from scholarpeer.llm import LLMError, base
from scholarpeer.schemas.paper import Paper, PaperSection


class FakeBackend:
    """Finds one triple in each chunk. The call number ``fails_at`` fails."""

    name = "claude_code"

    def __init__(self, fails_at=None):
        self.asked: list[str] = []
        self.fails_at = fails_at

    def complete(self, *, system, user, model, max_tokens):
        self.asked.append(user)
        if len(self.asked) == self.fails_at:
            raise LLMError("limit reached")
        return json.dumps([[user.split()[0], "studies", "scour"]])


@pytest.fixture
def run(monkeypatch, tmp_path):
    papers = [
        Paper(
            paper_id=Paper.make_id(title=name),
            title=name,
            sections=(PaperSection(heading="Method", level=1, text=f"{name} text", order=0),),
        )
        for name in ("alpha", "beta", "gamma")
    ]
    monkeypatch.setattr("scholarpeer.index.indexer.load_papers_from_corpus", lambda _: papers)
    monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)  # data/cache/graph
    config.reset_settings_cache()

    def graph_build(backend):
        monkeypatch.setattr(base, "_CACHED", backend)
        result = CliRunner().invoke(app, ["graph-build"])
        return result.exit_code, " ".join(result.output.split())

    yield graph_build
    config.reset_settings_cache()


def edges():
    return sorted(subject for subject, _ in GraphStore().graph.edges())


@pytest.mark.unit
def test_a_stopped_run_keeps_its_work_and_can_go_on(run):
    code, output = run(FakeBackend(fails_at=3))
    assert (code, edges()) == (1, ["alpha", "beta"])
    assert "Stopped: limit reached 2 new edges are saved." in output

    second = FakeBackend()
    code, output = run(second)
    assert (code, edges()) == (0, ["alpha", "beta", "gamma"])
    assert len(second.asked) == 1  # only the chunk that was missing


@pytest.mark.unit
def test_a_graph_that_cannot_be_read_is_not_replaced(run, tmp_path):
    run(FakeBackend())
    path = tmp_path / "data" / "cache" / "graph" / "lightrag.pkl"
    cut = path.read_bytes()[:-20]
    path.write_bytes(cut)
    backend = FakeBackend()
    code, output = run(backend)
    assert (code, backend.asked) == (1, [])
    assert "cannot be read" in output
    assert path.read_bytes() == cut
