"""Tests for pdf_search_engine core functions.

Run: python tests/test_search_engine.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))

# Set dummy email so module loads without error
os.environ.setdefault("POLITE_EMAIL", "test@example.com")

import pdf_search_engine
from pdf_search_engine import (
    OpenAlexClient,
    download_pdf,
    title_hash,
    sanitize_filename,
    is_relevant,
    is_known,
    mark_known,
    DOMAIN_KEYWORDS,
)
from convert_to_markdown import (
    find_existing_md,
    list_pdfs,
    pdf_to_md_name,
    validate_markdown,
)


def test_title_hash_deterministic():
    """Same title should always produce same hash."""
    h1 = title_hash("Scour effects on offshore wind turbine foundations")
    h2 = title_hash("Scour effects on offshore wind turbine foundations")
    assert h1 == h2


def test_title_hash_case_insensitive():
    """Title hash should be case-insensitive."""
    h1 = title_hash("Scour Effects on Offshore Wind")
    h2 = title_hash("scour effects on offshore wind")
    assert h1 == h2


def test_title_hash_strips_punctuation():
    """Title hash should ignore punctuation."""
    h1 = title_hash("A Novel Approach: Scour Detection")
    h2 = title_hash("A Novel Approach Scour Detection")
    assert h1 == h2


def test_title_hash_length():
    """Title hash should be 16 characters."""
    h = title_hash("Any title here")
    assert len(h) == 16


def test_sanitize_filename_basic():
    """Should produce (Year Author) Title.pdf format."""
    result = sanitize_filename(
        "Lateral capacity of suction buckets",
        "10.1234/test",
        2024,
        ["Kyeong Sun Kim", "John Doe"],
    )
    assert result.startswith("(2024 Kim)")
    assert result.endswith(".pdf")
    assert "Lateral capacity" in result


def test_sanitize_filename_no_year():
    """Should use XXXX for unknown year."""
    result = sanitize_filename("Test title", "", None, ["Author"])
    assert "(XXXX Author)" in result


def test_sanitize_filename_no_authors():
    """Should use Unknown for missing authors."""
    result = sanitize_filename("Test title", "", 2024, [])
    assert "(2024 Unknown)" in result


def test_sanitize_filename_strips_illegal_chars():
    """Should remove characters illegal in filenames."""
    result = sanitize_filename('Title with "quotes" and <brackets>', "", 2024, ["Auth"])
    assert '"' not in result
    assert '<' not in result
    assert '>' not in result


def test_sanitize_filename_cleans_the_author():
    """The author comes from a search service, too, and must not lead to another folder."""
    for name, expected in {
        "Ann O/Neil": "ONeil",
        "x/../../../elsewhere/evil": "x......elsewhereevil",
        "Wh?t": "Wht",
        "Ann\tLee": "Lee",
        " ": "Unknown",
        "??": "Unknown",
    }.items():
        assert sanitize_filename("Test title", "", 2024, [name]) == f"(2024 {expected}) Test title.pdf"


def test_is_relevant_positive():
    """Should match domain keywords in title."""
    assert is_relevant("Scour effects on offshore wind turbine foundation")
    assert is_relevant("Finite element analysis of pile capacity")
    assert is_relevant("Machine learning for geotechnical prediction")
    assert is_relevant("Centrifuge modelling of suction caisson")


def test_is_relevant_negative():
    """Should reject non-domain titles."""
    assert not is_relevant("Quantum computing algorithms for optimization")
    assert not is_relevant("Social media marketing strategies")
    assert not is_relevant("")
    assert not is_relevant(None)


def test_domain_keywords_count():
    """Should have a substantial keyword set."""
    assert len(DOMAIN_KEYWORDS) >= 50


def test_is_known_and_mark_known():
    """Known paper tracking should work bidirectionally."""
    known = set()
    assert not is_known("10.1234/test", "Test Paper", known)
    mark_known("10.1234/test", "Test Paper", known)
    assert is_known("10.1234/test", "Test Paper", known)
    assert is_known("10.1234/test", "Different Title", known)  # DOI match
    assert is_known("", "Test Paper", known)  # title hash match


def test_pdf_to_md_name():
    """Should convert .pdf extension to .md."""
    assert pdf_to_md_name("(2024 Kim) Paper Title.pdf") == "(2024 Kim) Paper Title.md"


def test_validate_markdown_valid():
    """Valid markdown should pass validation."""
    para = "This is a proper paragraph with enough words and content to pass the quality validation checks in the converter. " * 3
    text = (para + "\n\n") * 5  # 5 paragraphs of substantial text
    is_valid, issues = validate_markdown(text, "test.pdf")
    assert is_valid, f"Should be valid but got issues: {issues}"
    assert len(issues) == 0


def test_validate_markdown_too_short():
    """Very short text should fail validation."""
    is_valid, issues = validate_markdown("Short.", "test.pdf")
    assert not is_valid
    assert any("too short" in i for i in issues)


def test_validate_markdown_too_few_words():
    """Text with too few words should fail validation."""
    is_valid, issues = validate_markdown("A " * 50, "test.pdf")  # 50 single-char words
    assert not is_valid


def test_validate_markdown_few_paragraphs():
    """Text with too few paragraphs should fail."""
    text = "This is one long paragraph with many words but no paragraph breaks at all " * 20
    is_valid, issues = validate_markdown(text, "test.pdf")
    assert not is_valid
    assert any("paragraph" in i for i in issues)


class _FakeResponse:
    """Minimal stand-in for a streamed requests.Response."""

    status_code = 200

    def __init__(self, content_type, chunks, json_data=None):
        self.headers = {"Content-Type": content_type}
        self._chunks = chunks
        self._json = json_data or {}

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=8192):
        yield from self._chunks

    def json(self):
        return self._json


def test_download_pdf_non_pdf_leaves_no_file():
    """A download that is not a PDF (HTML landing page) must leave no file behind."""
    fake = _FakeResponse("text/html; charset=utf-8", [b"<!DOCTYPE html><html>paywall</html>"])
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "paper.pdf"
        with mock.patch.object(pdf_search_engine.requests, "get", return_value=fake):
            ok = download_pdf("https://example.org/landing", target)
        assert ok is False
        assert not target.exists(), "non-PDF download left an empty file behind"


def test_openalex_sends_api_key_not_email():
    """OpenAlex dropped the mailto polite pool; the client sends its API key instead."""
    fake = _FakeResponse("application/json", [], json_data={"results": []})
    with mock.patch.object(pdf_search_engine, "OPENALEX_API_KEY", "test-key", create=True), \
            mock.patch.object(pdf_search_engine.requests, "get", return_value=fake) as get:
        OpenAlexClient().search("suction caisson", max_results=5)
    params = get.call_args.kwargs["params"]
    assert "mailto" not in params
    assert "api_key" not in params  # the key goes in a header, never in a logged URL
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_openalex_without_key_sends_no_key():
    """Without OPENALEX_API_KEY the request runs keyless (shared free budget)."""
    fake = _FakeResponse("application/json", [], json_data={"results": []})
    with mock.patch.object(pdf_search_engine, "OPENALEX_API_KEY", "", create=True), \
            mock.patch.object(pdf_search_engine.requests, "get", return_value=fake) as get:
        OpenAlexClient().search("suction caisson", max_results=5)
    params = get.call_args.kwargs["params"]
    assert "api_key" not in params
    assert "mailto" not in params
    assert "Authorization" not in get.call_args.kwargs.get("headers", {})


# ── Whole runs, with a stand-in for the network ───────────────────────

PDF = b"%PDF-1.7\n" + b"x" * 20_000


class Reply:
    """The parts of a requests.Response that the program uses."""

    def __init__(self, data=None, body=b"", content_type="application/json", status=200, **headers):
        self.data, self.body, self.status_code = data, body, status
        self.headers = {"Content-Type": content_type, **headers}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise pdf_search_engine.requests.HTTPError(self.status_code)

    def json(self):
        return self.data

    def iter_content(self, chunk_size):
        return (self.body[i:i + chunk_size] for i in range(0, len(self.body), chunk_size))


@contextmanager
def fake_web(download, works=()):
    """Answer all requests: OpenAlex finds ``works``, ``download(url)`` answers the rest.

    Yields the folder for the PDFs and the list of requests: (url, parameters, headers).
    """
    engine, calls = pdf_search_engine, []

    def get(url, params=None, headers=None, **_):
        calls.append((url, params or {}, headers or {}))
        if "api.openalex.org" in url:
            return Reply({"results": [w for w in works if w["query"] == params["search"]]})
        if "api.semanticscholar.org" in url:
            return Reply({"data": []})
        if "api.crossref.org" in url:
            return Reply({"message": {"items": []}})
        return download(url)

    names = ["DOWNLOAD_DIR", "LIT_REVIEW_DIR", "LOG_FILE", "DEDUP_FILE", "MIN_YEAR",
             "OPENALEX_API_KEY", "S2_API_KEY", "REQUEST_DELAY"]
    saved = {name: getattr(engine, name) for name in names}
    real_get = engine.requests.get
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        engine.DOWNLOAD_DIR, engine.LIT_REVIEW_DIR = folder, folder / "markdown"
        engine.LOG_FILE, engine.DEDUP_FILE = folder / "download_log.json", folder / "known_papers.json"
        engine.REQUEST_DELAY = 0
        engine.requests.get = get
        try:
            yield folder, calls
        finally:
            engine.requests.get = real_get
            for name, value in saved.items():
                setattr(engine, name, value)


def work(query, number, pdf_url=None):
    """One search result of OpenAlex."""
    return {
        "query": query,
        "doi": f"https://doi.org/10.1234/{number}",
        "title": f"Scour test {number}",
        "publication_year": 2024,
        "authorships": [{"author": {"display_name": "Ann Lee"}}],
        "open_access": {"oa_url": f"https://journal.example/{number}"},
        "best_oa_location": {"pdf_url": pdf_url},
        "cited_by_count": 1,
    }


def test_is_relevant_names_and_acronyms():
    """Keywords with capitals (CPT, OpenSees) should match titles too."""
    assert all(is_relevant(title) for title in DOMAIN_KEYWORDS)
    assert is_relevant("LRFD calibration of shallow footings")
    assert not is_relevant("Female students in engineering")


def test_stopped_download_leaves_no_file():
    """Half a PDF must not stay in the folder, or the next run takes the paper as known."""
    class Stopped(Reply):
        def iter_content(self, chunk_size):
            yield PDF[:chunk_size]
            raise KeyboardInterrupt

    with fake_web(lambda url: Stopped(content_type="application/pdf"), [work("scour", 1)]) as (folder, _):
        try:
            pdf_search_engine.run_pipeline([{"name": "t", "queries": ["scour"]}])
            raise AssertionError("the run was not stopped")
        except KeyboardInterrupt:
            pass
        assert [f.name for f in folder.iterdir()] == []


def test_empty_file_of_an_earlier_version_is_replaced():
    """Empty files that an earlier version left behind should be downloaded again."""
    with fake_web(lambda url: Reply(body=PDF, content_type="application/pdf"), [work("scour", 1)]) as (folder, _):
        target = folder / "(2024 Lee) Scour test 1.pdf"
        target.touch()
        pdf_search_engine.run_pipeline([{"name": "t", "queries": ["scour"]}])
        assert target.read_bytes() == PDF
        assert not list(folder.glob("*.part"))


def test_file_held_by_another_program():
    """A virus scanner that reads the new file for a moment must cost neither the paper nor the run."""
    held, real_replace = [], Path.replace

    def replace(self, target):
        if len(held) < 3:
            held.append(self.name)
            raise PermissionError(13, "The file is used by another process")
        return real_replace(self, target)

    with fake_web(lambda url: Reply(body=PDF, content_type="application/pdf"), [work("scour", 1)]) as (folder, _):
        (folder / "download.part").write_text("not ours", encoding="utf-8")
        with mock.patch.object(Path, "replace", replace), \
                mock.patch.object(Path, "unlink", side_effect=PermissionError(13, "still used")), \
                mock.patch.object(pdf_search_engine.time, "sleep"):
            pdf_search_engine.run_pipeline([{"name": "t", "queries": ["scour"]}])
        assert (folder / "(2024 Lee) Scour test 1.pdf").read_bytes() == PDF
        assert (folder / "download.part").read_text(encoding="utf-8") == "not ours"
        assert held == [f"download.{os.getpid()}.part"] * 3  # two runs at once use two names


def test_state_is_saved_after_each_topic():
    """A run that stops in the second topic should keep the results of the first."""
    def download(url):
        if url.endswith("/2"):
            raise KeyboardInterrupt
        return Reply(body=PDF, content_type="application/pdf")

    with fake_web(download, [work("a", 1), work("b", 2)]) as (folder, _):
        try:
            pdf_search_engine.run_pipeline([{"name": n, "queries": [n]} for n in ("a", "b")])
            raise AssertionError("the run was not stopped")
        except KeyboardInterrupt:
            pass
        log = json.loads((folder / "download_log.json").read_text(encoding="utf-8"))
        assert [entry["title"] for entry in log] == ["Scour test 1"]
        assert "10.1234/1" in json.loads((folder / "known_papers.json").read_text(encoding="utf-8"))


def test_requests_carry_year_limit_and_key():
    """--min-year reaches all sources; the OpenAlex key and the email stay out of its URL."""
    with fake_web(None) as (_, calls):
        pdf_search_engine.MIN_YEAR = 2024
        pdf_search_engine.OPENALEX_API_KEY = "openalex-key"
        pdf_search_engine.S2_API_KEY = "s2-key"
        pdf_search_engine.run_pipeline([{"name": "t", "queries": ["scour"]}], test_mode=True)
        (_, openalex, openalex_headers), (_, s2, s2_headers), (_, crossref, _) = calls
        assert openalex["filter"].startswith("from_publication_date:2024-01-01")
        assert s2["year"] == "2024-"
        assert crossref["filter"] == "from-pub-date:2024"
        assert (openalex["per_page"], s2["limit"], crossref["rows"]) == (10, 10, 10)
        assert openalex_headers == {"Authorization": "Bearer openalex-key"}
        assert s2_headers == {"x-api-key": "s2-key"}
        assert "mailto" not in openalex


def test_rate_limit():
    """Wait as long as the server asks, but not for the next day."""
    engine = pdf_search_engine
    for asked, requests_sent, waits, papers in (("11", 2, [12], 1), ("60", 2, [61], 1), (None, 2, [10], 1), ("39000", 1, [], 0)):
        limited = Reply(status=429, **({"Retry-After": asked} if asked else {}))
        replies = [limited, Reply({"results": [work("scour", 1)]})]
        slept, real_get, real_sleep = [], engine.requests.get, engine.time.sleep
        engine.requests.get = lambda *_, **__: replies.pop(0)
        engine.time.sleep = slept.append
        try:
            found = engine.OpenAlexClient().search("scour")
        finally:
            engine.requests.get, engine.time.sleep = real_get, real_sleep
        assert (2 - len(replies), slept, len(found)) == (requests_sent, waits, papers), asked


def test_direct_pdf_link_comes_first():
    """The PDF link of OpenAlex should win over the web page of the paper."""
    works = [work("scour", 1, pdf_url="https://repository.example/1.pdf"), work("scour", 2)]
    with fake_web(None, works):
        found = pdf_search_engine.OpenAlexClient().search("scour")
    assert [p["pdf_url"] for p in found] == ["https://repository.example/1.pdf", "https://journal.example/2"]


def test_unpaywall_is_asked_for_relevant_papers_only():
    """A title that is left out later costs no request."""
    class Search:
        def search(self, *_, **__):
            return [{"title": title, "doi": doi, "pdf_url": None}
                    for title, doi in (("Cooking with herbs", "10.1/a"), ("Scour near piles", "10.1/b"))]

    unpaywall = mock.Mock()
    unpaywall.get_pdf_url.return_value = "https://repository.example/1.pdf"
    with mock.patch.object(pdf_search_engine, "REQUEST_DELAY", 0):
        found = pdf_search_engine.search_topic(
            {"name": "t", "queries": ["q"]}, (Search(), Search(), unpaywall, Search()), set())
    assert unpaywall.get_pdf_url.call_args_list == [mock.call("10.1/b")]
    assert [p["pdf_url"] for p in found] == [None, "https://repository.example/1.pdf"]


def test_converted_papers_are_known():
    """Without known_papers.json, papers in the Markdown folder should count as known."""
    with fake_web(None) as (folder, _):
        (folder / "markdown").mkdir()
        (folder / "markdown" / "(2024 Lee) Scour a review.md").touch()
        known = pdf_search_engine.load_known_papers()
    assert is_known("", "Scour: a review", known)
    assert not is_known("", "Scour: another review", known)


# ── Conversion ────────────────────────────────────────────────────────

def test_pdf_to_md_name_never_keeps_the_pdf_name():
    """An upper-case extension must not make the Markdown overwrite the PDF."""
    assert pdf_to_md_name("Report.PDF") == "Report.md"


def test_list_pdfs_ignores_case():
    """PAPER.PDF belongs to the folder on Linux, too."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("a.pdf", "b.PDF", "c.md"):
            (Path(tmp) / name).touch()
        assert [f.name for f in list_pdfs(Path(tmp))] == ["a.pdf", "b.PDF"]
        assert list_pdfs(Path(tmp) / "missing") == []


def test_find_existing_md():
    """Same paper under another name: yes. Another paper of the same author: no."""
    pdf = "(2020 Zhang) Scour around monopile foundations in sand.pdf"
    names = {
        "(Zhang 2020)Scour around monopile foundations in sand.md": True,
        "(2020 Zhang et al.) Scour around monopile foundations in sand.md": True,
        "(2020 Zhang) Scour around monopile foundations in clay.md": False,
        "(2021 Zhang) Scour around monopile foundations in sand.md": False,
    }
    for name, expected in names.items():
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / name).touch()
            assert (find_existing_md(pdf, Path(tmp)) is not None) == expected, name


def test_convert_folder():
    """The command should convert every PDF of a folder and write its log there."""
    import pymupdf

    paragraph = "The pile was pushed sideways in dry sand and its movement was measured. " * 8
    titles = ["Scour around monopile groups", "Bearing capacity of monopile foundations"]
    script = Path(__file__).parent.parent / "convert_to_markdown.py"
    with tempfile.TemporaryDirectory() as tmp:
        pdf_dir, md_dir = Path(tmp) / "pdfs", Path(tmp) / "markdown"
        pdf_dir.mkdir()
        for title in titles:
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((72, 72), title, fontsize=18)
                for i in range(4):
                    page.insert_textbox((72, 100 + i * 150, 520, 240 + i * 150), paragraph, fontsize=11)
                doc.save(pdf_dir / f"(2020 Zhang) {title}.pdf")
        run = subprocess.run(
            [sys.executable, str(script), "--pdf-dir", str(pdf_dir), "--output-dir", str(md_dir)],
            capture_output=True, text=True, errors="replace",
        )
        assert run.returncode == 0, run.stderr[-500:]
        for title in titles:
            text = (md_dir / f"(2020 Zhang) {title}.md").read_text(encoding="utf-8")
            assert title in text and "The pile was pushed sideways" in text
        assert (pdf_dir / "conversion_log.json").exists()


# ── Runner ────────────────────────────────────────────────────────────

def run_all():
    tests = [
        test_title_hash_deterministic,
        test_title_hash_case_insensitive,
        test_title_hash_strips_punctuation,
        test_title_hash_length,
        test_sanitize_filename_basic,
        test_sanitize_filename_no_year,
        test_sanitize_filename_no_authors,
        test_sanitize_filename_strips_illegal_chars,
        test_sanitize_filename_cleans_the_author,
        test_is_relevant_positive,
        test_is_relevant_negative,
        test_domain_keywords_count,
        test_is_known_and_mark_known,
        test_pdf_to_md_name,
        test_validate_markdown_valid,
        test_validate_markdown_too_short,
        test_validate_markdown_too_few_words,
        test_validate_markdown_few_paragraphs,
        test_download_pdf_non_pdf_leaves_no_file,
        test_openalex_sends_api_key_not_email,
        test_openalex_without_key_sends_no_key,
        test_is_relevant_names_and_acronyms,
        test_stopped_download_leaves_no_file,
        test_empty_file_of_an_earlier_version_is_replaced,
        test_file_held_by_another_program,
        test_state_is_saved_after_each_topic,
        test_requests_carry_year_limit_and_key,
        test_rate_limit,
        test_direct_pdf_link_comes_first,
        test_unpaywall_is_asked_for_relevant_papers_only,
        test_converted_papers_are_known,
        test_pdf_to_md_name_never_keeps_the_pdf_name,
        test_list_pdfs_ignores_case,
        test_find_existing_md,
        test_convert_folder,
    ]

    passed = 0
    failed = 0
    for test in tests:
        name = test.__name__
        try:
            test()
            passed += 1
            print(f"  PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {name}: {e}")
        except Exception as e:
            failed += 1
            print(f"  ERROR {name}: {type(e).__name__}: {e}")

    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    return failed == 0


if __name__ == "__main__":
    print("Running pdf_search_engine tests...\n")
    success = run_all()
    sys.exit(0 if success else 1)
