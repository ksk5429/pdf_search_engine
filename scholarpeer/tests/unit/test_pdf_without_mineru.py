"""PDFs on a computer without MinerU and GROBID: parsed text and page images."""

from __future__ import annotations

import pymupdf
import pytest

from scholarpeer import config
from scholarpeer.index.colpali_indexer import _render_pdf_pymupdf
from scholarpeer.ingest.mineru import MinerUParser
from scholarpeer.ingest.pipeline import IngestPipeline


@pytest.fixture
def pdf(tmp_path):
    path = tmp_path / "(2021 Lee) Scour near monopiles.pdf"
    doc = pymupdf.open()
    for heading, text in (
        ("1 Introduction", "Scour around monopiles was measured with sonar in a flume."),
        ("2 Results", "The scour depth reached one pile diameter after two hours."),
    ):
        page = doc.new_page()
        page.insert_text((72, 90), heading, fontsize=20)
        page.insert_text((72, 130), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path


@pytest.mark.unit
def test_text_is_parsed(monkeypatch, tmp_path, pdf):
    monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)
    monkeypatch.setattr(MinerUParser, "_detect_backend", staticmethod(lambda: "pymupdf4llm"))
    result = IngestPipeline(out_dir=tmp_path / "corpus", use_grobid=False).ingest_pdf(pdf)
    assert result.paper.title == "Scour near monopiles"
    assert "measured with sonar" in result.markdown_path.read_text(encoding="utf-8")
    assert any("one pile diameter" in s.text for s in result.paper.sections)


@pytest.mark.unit
def test_pages_become_images(pdf):
    images = _render_pdf_pymupdf(pdf, dpi=72)
    assert [i.size for i in images] == [(595, 842), (595, 842)]
    assert len(_render_pdf_pymupdf(pdf, dpi=72, max_pages=1)) == 1
