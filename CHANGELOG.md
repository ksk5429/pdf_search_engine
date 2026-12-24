# Changelog

## Unreleased (2026-12-25)

### Fixed
- A download that is not a PDF no longer leaves an empty `.pdf` file behind.
- OpenAlex: the email `mailto` pool is gone; an optional `OPENALEX_API_KEY` is sent as a bearer token.
- scholarpeer: current Claude models (Opus 5.6, Sonnet 5.6, Haiku 5.5); the API backend leaves room for adaptive thinking in `max_tokens` and logs empty replies with their stop reason.
- scholarpeer: ColPali loads in bfloat16 (float32 without CUDA bf16) and sanitises NaN pages; GROBID container starts on cgroup v2 and its health check no longer needs curl.
- CI runs both test suites on Python 3.11 to 3.14 with current action versions.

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
