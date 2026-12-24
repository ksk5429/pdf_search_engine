"""The whole ``scholarpeer review`` command with stand-ins for Qdrant and the models."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from scholarpeer import config
from scholarpeer.cli import app
from scholarpeer.llm import LLMError, base
from scholarpeer.schemas.paper import Paper
from scholarpeer.schemas.retrieval import Chunk, RetrievalHit

KNOWN = Paper.make_id(title="A paper of the corpus")
LOST = "a query that ends the connection"


class FakeRetriever:
    """Finds the same passage for every query and logs it like ``HybridRetriever``."""

    empty = False

    def search(self, query, *, log_to=None, rerank=True):
        if self.empty:
            return []
        if query.query == LOST:
            raise ConnectionError("the database is gone")
        chunk = Chunk(
            chunk_id="abc123def456",
            paper_id=KNOWN,
            text="Scour was measured with sonar.",
            token_count=6,
            order_in_paper=0,
        )
        hits = [RetrievalHit(chunk=chunk, score=0.9, rank=0, retriever="fused")]
        if log_to is not None:
            log_to.append(query, hits)
        return hits


class FakeBackend:
    """Answers like the critic, the formatter or a specialist, depending on the prompt."""

    name = "claude_code"

    def __init__(self):
        self.specialist = json.dumps(
            [
                {
                    "severity": "major",
                    "comment": "The scour depth is not compared with earlier tests.",
                    "evidence_citations": [f"SP:{KNOWN}"],
                }
            ]
        )
        self.novelty = self.specialist
        self.critic = '["scour depth near monopiles"]'
        self.formatted = f"## Summary\n\nThe comparison is missing [SP:{KNOWN}]."

    def complete(self, *, system, user, model, max_tokens):
        if "meta-reviewer" in system:
            answer = self.critic
        elif "format peer reviews" in system:
            answer = self.formatted
        else:
            answer = self.novelty if "NOVELTY" in system else self.specialist
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def backend(monkeypatch, tmp_path):
    fake = FakeBackend()
    monkeypatch.setattr(base, "_CACHED", fake)
    monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)  # data/corpus and data/cache
    monkeypatch.setattr("scholarpeer.retrieve.hybrid.HybridRetriever", FakeRetriever)
    monkeypatch.setattr("scholarpeer.ingest.grobid.GrobidClient.is_alive", lambda self: False)
    config.reset_settings_cache()
    yield fake
    config.reset_settings_cache()


PAPER = "# Abstract\n\nWe study scour.\n\n# Method\n\n" + "We measure the scour depth. " * 10


def run_review(folder, text=PAPER, output="out.md"):
    target = folder / "(2024 Lee) A target paper.md"
    target.write_text(text, encoding="utf-8")
    result = CliRunner().invoke(app, ["review", str(target), "--output", str(folder / output)])
    return result, " ".join(result.output.split())


@pytest.mark.unit
def test_retrieved_citations_give_no_warning(backend, tmp_path):
    result, output = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    assert "WARNING" not in output
    assert (tmp_path / "out.md").read_text(encoding="utf-8") == backend.formatted
    review = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(review["comments"]) == 5
    assert review["recommendation"] == "major revision"


@pytest.mark.unit
def test_citations_invented_by_the_formatter_are_named(backend, tmp_path):
    backend.formatted += " See [SP:ffffffffffff] and [DOI:10.1000/invented]."
    result, output = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    assert "WARNING: 2 ungrounded citations: SP:ffffffffffff, DOI:10.1000/invented" in output


@pytest.mark.unit
def test_a_review_without_sources_says_so(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeRetriever, "empty", True)
    result, output = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    assert "WARNING: no passage was found in the index" in output


@pytest.mark.unit
@pytest.mark.parametrize("text", ["", "1\n\n2\n\nPage 3\n"])  # what a scanned PDF can give
def test_a_paper_without_text_is_not_reviewed(backend, tmp_path, text):
    result, output = run_review(tmp_path, text=text)
    assert result.exit_code == 2
    assert "Hardly any text in" in output
    assert not (tmp_path / "out.json").exists()


@pytest.mark.unit
def test_the_two_results_do_not_overwrite_each_other(backend, tmp_path):
    result, output = run_review(tmp_path, output="out.json")
    assert result.exit_code == 2
    assert "names the Markdown file" in output


@pytest.mark.unit
def test_a_citation_in_brackets_is_shown_as_it_is(backend, tmp_path):
    comment = {"severity": "minor", "comment": "The reference is unclear."}
    backend.novelty = json.dumps([comment | {"evidence_citations": ["[/smith 2020]"]}])
    result, output = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    assert "WARNING: 1 ungrounded citations: [/smith 2020]" in output
    assert (tmp_path / "out.md").exists()


@pytest.mark.unit
def test_a_lost_database_does_not_cost_the_finished_comments(backend, tmp_path):
    backend.critic = json.dumps([LOST])
    result, _ = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    review = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(review["comments"]) == 5


@pytest.mark.unit
def test_a_failed_formatter_keeps_the_draft(backend, tmp_path):
    backend.formatted = ""  # what both backends return for a cut or refused answer
    result, output = run_review(tmp_path)
    assert result.exit_code == 1
    assert "Review failed: The formatter returned no text" in output
    assert not (tmp_path / "out.md").exists()
    assert len(json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["comments"]) == 5


@pytest.mark.unit
def test_no_review_when_every_specialist_fails(backend, tmp_path):
    backend.specialist = backend.novelty = LLMError("not logged in")
    result, output = run_review(tmp_path)
    assert result.exit_code == 1
    assert "Review failed: No specialist returned a comment" in output
    assert not (tmp_path / "out.md").exists()
    assert not (tmp_path / "out.json").exists()


@pytest.mark.unit
def test_a_review_without_one_specialist_says_so(backend, tmp_path):
    backend.novelty = LLMError("overloaded")
    backend.critic = LLMError("overloaded")
    result, output = run_review(tmp_path)
    assert result.exit_code == 0, result.exception
    review = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert len(review["comments"]) == 4
    assert review["summary"].endswith("No comments from: novelty.")
    incomplete = "none: the review is incomplete, no comments from novelty"
    assert review["recommendation"] == incomplete
    assert f"WARNING: recommendation {incomplete}" in output
