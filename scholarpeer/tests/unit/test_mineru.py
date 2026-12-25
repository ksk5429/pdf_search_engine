"""Unit tests for the MinerU wrapper. A stand-in writes the files that magic-pdf 1.3.12 writes."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scholarpeer.ingest import mineru
from scholarpeer.ingest.mineru import MinerUParser, MinerUResult

FALLBACK = MinerUResult("", (), (), (), (), {}, "pymupdf4llm")


@pytest.fixture
def parser(monkeypatch, tmp_path):
    monkeypatch.setattr(MinerUParser, "_detect_backend", staticmethod(lambda: "mineru"))
    monkeypatch.setattr(MinerUParser, "_parse_pymupdf4llm", lambda self, pdf_path: FALLBACK)
    return MinerUParser(output_dir=tmp_path)


def magic_pdf(monkeypatch, writes_files):
    def run(cmd, **_):
        assert cmd[0] == "magic-pdf"
        stem, out = Path(cmd[cmd.index("-p") + 1]).stem, Path(cmd[cmd.index("-o") + 1])
        if writes_files:
            folder = out / stem / "auto"
            folder.mkdir(parents=True)
            blocks = [{"type": "text", "text": "Scour"}, {"type": "table"}, {"type": "image"}]
            files = {
                f"{stem}.md": "# Method\n\nWe measure scour.\n",
                f"{stem}_content_list.json": json.dumps(blocks),
                f"{stem}_middle.json": json.dumps({"pdf_info": [{"para_blocks": []}]}),
                f"{stem}_model.json": "[]",
            }
            for name, text in files.items():
                (folder / name).write_text(text, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(mineru.subprocess, "run", run)


@pytest.mark.unit
def test_reads_the_files_of_magic_pdf(parser, monkeypatch):
    magic_pdf(monkeypatch, writes_files=True)
    result = parser.parse(Path("paper.pdf"))
    assert result.backend == "mineru"
    assert [s.heading for s in result.sections] == ["Method"]
    assert (len(result.figures), len(result.tables)) == (1, 1)


@pytest.mark.unit
def test_falls_back_when_magic_pdf_wrote_nothing(parser, monkeypatch):
    magic_pdf(monkeypatch, writes_files=False)
    assert parser.parse(Path("paper.pdf")) is FALLBACK


@pytest.mark.unit
def test_text_of_another_pdf_with_the_same_name_is_not_used(parser, monkeypatch):
    magic_pdf(monkeypatch, writes_files=True)
    assert parser.parse(Path("a/manuscript.pdf")).backend == "mineru"
    magic_pdf(monkeypatch, writes_files=False)
    assert parser.parse(Path("b/manuscript.pdf")) is FALLBACK


@pytest.mark.unit
def test_old_files_that_cannot_be_deleted_are_an_error(parser, monkeypatch):
    magic_pdf(monkeypatch, writes_files=True)
    assert parser.parse(Path("a/manuscript.pdf")).backend == "mineru"

    def held_by_another_program(path, ignore_errors=False):
        if not ignore_errors:
            raise PermissionError(path)

    monkeypatch.setattr(mineru.shutil, "rmtree", held_by_another_program)
    magic_pdf(monkeypatch, writes_files=False)
    with pytest.raises(PermissionError):
        parser.parse(Path("b/manuscript.pdf"))
