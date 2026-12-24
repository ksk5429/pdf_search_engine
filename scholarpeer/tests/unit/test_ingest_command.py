"""Unit tests for the files that ``scholarpeer ingest`` takes."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from scholarpeer import config
from scholarpeer.cli import app
from scholarpeer.ingest.pipeline import list_pdfs


@pytest.fixture
def ingest(monkeypatch, tmp_path):
    """Runs the command. The folders of the settings do not exist, as on a new computer."""
    monkeypatch.setenv("SP_PDF_DIR", str(tmp_path / "no_pdfs"))
    monkeypatch.setenv("SP_CORPUS_DIR", str(tmp_path / "no_markdown"))
    monkeypatch.setattr(config, "_REPO_ROOT", tmp_path)  # data/corpus and data/cache
    config.reset_settings_cache()

    def run(*options):
        result = CliRunner().invoke(app, ["ingest", "--no-grobid", *options])
        return result.exit_code, " ".join(result.output.split())

    yield run
    config.reset_settings_cache()


@pytest.mark.unit
def test_a_missing_folder_in_an_option_is_named(ingest, tmp_path):
    code, output = ingest("--md-dir", str(tmp_path / "markdwon"))
    assert code == 2
    assert "does not exist" in output


@pytest.mark.unit
def test_missing_folders_in_the_settings_are_an_error(ingest):
    code, output = ingest()
    assert code == 2
    assert "No PDF in" in output


@pytest.mark.unit
def test_one_folder_is_enough(ingest, tmp_path):
    folder = tmp_path / "md"
    folder.mkdir()
    (folder / "(2024 Lee) Scour.md").write_text("# Method\n\nWe measure.\n", encoding="utf-8")
    code, output = ingest("--md-dir", str(folder))
    assert code == 0
    assert "1 papers persisted" in output


@pytest.mark.unit
def test_list_pdfs_ignores_case(tmp_path):
    for name in ("a.pdf", "B.PDF", "c.txt"):
        (tmp_path / name).write_bytes(b"%PDF")
    assert sorted(f.name for f in list_pdfs(tmp_path)) == ["B.PDF", "a.pdf"]
