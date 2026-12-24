"""Unit test for ``scholarpeer index-visual`` with a stand-in for the ColPali model."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from scholarpeer.cli import app
from scholarpeer.index.colpali_indexer import VisualIndexResult
from scholarpeer.schemas.paper import Paper


@pytest.mark.unit
def test_pages_are_counted_and_errors_shown(monkeypatch, tmp_path):
    papers = []
    for title in ("Good", "Broken"):
        pdf = tmp_path / f"{title}.pdf"
        pdf.write_bytes(b"%PDF")
        papers.append(Paper(paper_id=Paper.make_id(title=title), title=title, source_pdf=pdf))

    class FakeIndexer:
        def index_pdf(self, pdf_path, paper_id):
            if pdf_path.stem == "Broken":
                return VisualIndexResult(paper_id, pdf_path, 0, 0.1, error="render: no pages")
            return VisualIndexResult(paper_id, pdf_path, 3, 0.1)

    monkeypatch.setattr("scholarpeer.index.colpali_indexer.ColPaliIndexer", FakeIndexer)
    monkeypatch.setattr("scholarpeer.index.indexer.load_papers_from_corpus", lambda _: papers)
    result = CliRunner().invoke(app, ["index-visual", "--pdf-dir", str(tmp_path)])
    assert result.exit_code == 0, result.exception
    assert "Not indexed: Broken.pdf: render: no pages" in result.output
    assert "3 pages total" in result.output
