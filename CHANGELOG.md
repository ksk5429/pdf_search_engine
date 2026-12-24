# Changelog

## Unreleased (2026-12-25)

If you used an earlier version, delete `known_papers.json` once. It can name papers of which only an empty
file arrived. The next run builds the list again from the Markdown folder and the PDFs that are there.

### Added
- `scholarpeer/`, an AI co-reviewer for manuscripts (19 April 2026, see its [changelog](scholarpeer/CHANGELOG.md)).
- An optional API key for Semantic Scholar (`S2_API_KEY`).
- 35 tests of the search and the converter, 17 of them from 17 April 2026.

### Changed
- All searches wait after HTTP 429 as long as the server asks, up to a minute.
- OpenAlex: the direct PDF link is used before the link to the web page of the paper.
- Unpaywall is asked only for papers that pass the relevance filter.
- `conversion_log.json` lies in the folder given with `--pdf-dir`.
- An unknown `--topic` ends with exit code 1.

### Fixed
- The search program starts. Version 2026.04.1 stops with a `SyntaxError` (fixed on 17 April 2026).
- A download that is not a PDF no longer leaves an empty `.pdf` file behind.
- A download that stops half way no longer counts as a known paper, if the server names the length.
- The name of the author is cleaned in file names. Papers by "O/Neil" were never saved, and a crafted name
  could write a PDF outside the download folder.
- The state is saved after each topic, not only at the end.
- `--min-year` reaches all three searches; the test mode limits CrossRef, too.
- Keywords with capital letters (OpenSees, CPT, FEM and five others) are found in titles.
- Papers in the Markdown folder count as known when `known_papers.json` is missing (titles up to 120 characters).
- CrossRef: papers that appeared online only have a year; titles with line breaks give valid file names.
- Two papers of one author and year with similar titles are both converted, unless one title is the beginning
  of the other and has 60 letters or more.
- `--single` and `--recheck` work when the output folder does not exist.
- `PAPER.PDF` is found on Linux, too, and converted into `PAPER.md`.
- `pip install .` works with current setuptools, and the package version matches the release (2026.4.1).
- The `convert` extra leaves out pymupdf4llm 2.0, an empty release that Python 3.10 and 3.15 would get.
- OpenAlex: the email `mailto` pool is gone; an optional `OPENALEX_API_KEY` is sent as a bearer token.
- scholarpeer: current Claude models (Opus 5.6, Sonnet 5.6, Haiku 5.5); the API backend leaves room for adaptive thinking in `max_tokens` and logs empty replies with their stop reason.
- scholarpeer: ColPali loads in bfloat16 (float32 without CUDA bf16) and sanitises NaN pages; GROBID container starts on cgroup v2 and its health check no longer needs curl.
- CI runs both test suites on Python 3.11 to 3.14, the search and the converter also on 3.10 and 3.15, with current action versions.

## 2026.04.1 (2026-04-17)

### Added
- Initial release: multi-source academic PDF search engine
- 4 API sources: OpenAlex, Semantic Scholar, CrossRef, Unpaywall
- Smart deduplication (DOI + MD5 title hash)
- Citation-sorted downloads, relevance filtering
- PDF validation (magic bytes, streaming, single-pass)
- PDF-to-Markdown conversion via pymupdf4llm
- Quality validation (garbled text, scanned PDF detection)
- 10 pre-configured research topics
- Configurable paths via environment variables and CLI args
