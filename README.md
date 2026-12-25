# PDF Search Engine + ScholarPeer

> **Status, 25 December 2026:** paused since April 2026; since then only corrections and two optional API keys (see the [changelog](CHANGELOG.md)). The tagged version v2026.04.1 does not start, so use the `main` branch. The test suites pass today (35 tests for the search engine, 82 ScholarPeer unit tests without torch or GPU) and a live OpenAlex search plus PDF download worked without a key; Semantic Scholar without a key answered only with rate-limit errors (HTTP 429). The ScholarPeer pipeline (GROBID, Qdrant, MinerU, ColPali, Claude agents) was not run again. Checked by an AI agent on Windows with Python 3.12 and 3.15; CI runs the tests on Python 3.10 to 3.15 (ScholarPeer on 3.11 to 3.14). Not checked by a person.

This repository ships two complementary tools:

1. **`pdf_search_engine.py` + `convert_to_markdown.py`** — multi-source academic PDF discovery + Markdown conversion (the original tool, see below).
2. **[`scholarpeer/`](scholarpeer/)** — a citation-grounded multi-agent AI co-reviewer built on top of the corpus you collect with the discovery tool. Implements the [blueprint for an AI co-reviewer](A%20blueprint%20for%20an%20AI%20co-reviewer.md): GROBID + MinerU ingest, Qdrant hybrid retrieval, MARG-style specialist agents (novelty / methodology / clarity / reproducibility / related-work), OpenScholar-style self-feedback, Haiku formatting, and a check that every citation key belongs to a passage that was found.

```
PDFs (pdf_search_engine.py)
    v
Markdown corpus (convert_to_markdown.py)
    v
ScholarPeer ingest -> Qdrant index -> Claude Agent SDK review
                                          with [SP:abc] citations
```

Validated end-to-end on April 19, 2026: 1,947 papers ingested, 135,754 chunks indexed in
local Qdrant, hybrid dense (BGE-M3) + BM25 retrieval working. These are the author's
measurements of April 2026 on the author's own corpus; they were not repeated. A review searches this local
corpus only; the OpenAlex and Semantic Scholar clients of ScholarPeer are not part of it yet.
See [`scholarpeer/README.md`](scholarpeer/README.md) for setup and limits, and [`scholarpeer/CHANGELOG.md`](scholarpeer/CHANGELOG.md) for the feature list.

---

## Original tool: PDF Search Engine

Multi-source academic PDF search and download engine with PDF-to-Markdown conversion. Discovers open-access papers from OpenAlex, Semantic Scholar, CrossRef, and Unpaywall.

## How It Works

```
Research Topics (10 configurable)
    |
    v
┌──────────┐  ┌──────────────────┐  ┌──────────┐
│ OpenAlex  │  │ Semantic Scholar │  │ CrossRef │
│ (primary) │  │ (citation graph) │  │ (DOIs)   │
└─────┬────┘  └────────┬─────────┘  └────┬─────┘
      └────────────────┼──────────────────┘
                       v
              Paper metadata pool
              (doi, title, year, authors, cited_by, pdf_url)
                       |
              Deduplication (DOI + MD5 title hash)
                       |
              Relevance filter (domain keywords)
                       |
              Unpaywall fallback (DOI -> OA PDF)
                       |
              Download + validate (magic bytes, size check)
                       |
              *.pdf -> pymupdf4llm -> *.md (with quality validation)
```

## Quick Start

```bash
git clone https://github.com/ksk5429/pdf_search_engine.git
cd pdf_search_engine
pip install requests

# Set your email (required by Unpaywall and the CrossRef polite pool). It is also
# sent in the User-Agent to every server that a PDF is fetched from.
# PowerShell: $env:POLITE_EMAIL = "you@example.com"
export POLITE_EMAIL=your@email.com

# Optional: two API keys. Set them only if you have one: with a wrong key every search
# of that source fails. OpenAlex works without one; Semantic Scholar then often answers
# only HTTP 429 (see Status).
# OpenAlex, free (https://openalex.org/settings/api): raises the daily budget from
# $0.10 shared per network to $1 per key
# export OPENALEX_API_KEY=your_key
# Semantic Scholar (https://www.semanticscholar.org/product/api)
# export S2_API_KEY=your_key

# Full search (all 10 topics, 50 queries)
python pdf_search_engine.py

# Test mode (2 topics, 2 queries each, at most 10 results per source; it downloads, too)
python pdf_search_engine.py --test

# Single topic
python pdf_search_engine.py --topic "scour"

# Only papers since 2023, at most 20 results per query and source (default: 2018, 50)
python pdf_search_engine.py --topic "scour" --min-year 2023 --max-results 20

# Custom query
python pdf_search_engine.py --query "suction caisson lateral capacity sand"

# Skip Semantic Scholar (if rate-limited)
python pdf_search_engine.py --no-s2

# Custom directories
python pdf_search_engine.py --download-dir ./pdfs --output-dir ./markdown

# Convert downloaded PDFs to Markdown (pymupdf4llm needs about 200 MB;
# its release 2.0 is an empty package that Python 3.10 and 3.15 would get)
pip install "pymupdf4llm!=2.0"
python convert_to_markdown.py
python convert_to_markdown.py --dry-run      # preview only
python convert_to_markdown.py --recheck      # re-validate existing
python convert_to_markdown.py --single "paper.pdf"
python convert_to_markdown.py --pdf-dir ./pdfs --output-dir ./markdown
```

Run the tests with `python tests/test_search_engine.py`. They need both packages, but no network.

## Features

- **4 API sources**: OpenAlex (primary), Semantic Scholar, CrossRef, Unpaywall
- **Smart deduplication**: DOI + MD5 title hash, persisted across runs in `known_papers.json`
- **Citation sorting**: Downloads highest-cited papers first
- **Relevance filtering**: 70+ domain keywords checked against titles
- **PDF validation**: Magic byte check on first chunk + minimum 10KB size
- **Streaming downloads**: Chunked transfer, single-pass validation (no double-fetch)
- **Crash-resilient**: State saved after each topic (resume where you left off)
- **Markdown quality validation**: Detects garbled text, scanned PDFs, empty extractions
- **File name matching**: `(2020 Lee) Title.pdf` is not converted again when `(Lee 2020)Title.md` exists; author, year and title have to be the same

## Research Topics

Ships with 10 pre-configured topics (edit `RESEARCH_TOPICS` in source):

| # | Topic | Example Queries |
|---|-------|----------------|
| 1 | Suction bucket foundations | suction caisson capacity, tripod cyclic loading |
| 2 | Scour detection | scour monitoring, natural frequency vibration |
| 3 | Structural health monitoring | SHM offshore wind, ambient vibration |
| 4 | Soil-structure interaction | p-y curves, Winkler models, dynamic impedance |
| 5 | Geotechnical reliability | Monte Carlo, LRFD, probabilistic capacity |
| 6 | Centrifuge modelling | physical modelling, similitude |
| 7 | Dimensional analysis | Buckingham Pi, scaling laws |
| 8 | Numerical modelling | FEM, OptumG2, OpenSeesPy, OpenFAST |
| 9 | Machine learning in geotechnics | autoencoders, transfer learning |
| 10 | Offshore wind design standards | DNV, IEC 61400, lifetime assessment |

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `POLITE_EMAIL` | (required) | Your email for Unpaywall and the CrossRef polite pool |
| `OPENALEX_API_KEY` | (none) | Optional free OpenAlex key, sent as a bearer token |
| `S2_API_KEY` | (none) | Optional Semantic Scholar key, sent as `x-api-key` |
| `PDF_DOWNLOAD_DIR` | `downloads/` next to the program | Where PDFs are saved |
| `PDF_OUTPUT_DIR` | `markdown/` next to the program | Where markdown files are saved |

After `pip install .` the programs lie among the installed packages, so set both folders then.

## API Rate Limits

Checked against each service's documentation on 25 December 2026; services change these terms often.

| API | Rate Limit | Handling |
|-----|-----------|----------|
| OpenAlex | No email pool any more. Without a key: one free budget of $0.10/day shared by everyone on your network (a search costs $0.001, so about 100 searches) and 10 requests/s. Free key: $1/day and 30 requests/s | 1s delay; key via `OPENALEX_API_KEY` |
| Semantic Scholar | Without a key: one pool of 1,000 requests/s shared by all unauthenticated users, so 429 errors are common. A free key starts at 1 request/s | 3s delay; key via `S2_API_KEY`; `--no-s2` to skip |
| CrossRef | Polite pool (email in `mailto`): 3 requests/s for searches, 3 concurrent; without email: 1 request/s, 1 concurrent | 1s delay |
| Unpaywall | Email required in every call (calls without one are rejected); 100K/day as commonly reported | 0.5s delay |

A full run sends 50 searches to each of the first three. When one of them answers "too many requests"
(HTTP 429), the program waits as long as the server asks, or 10, 20 and 40 seconds. It goes on without that
answer when none of this helps or when the server asks for more than a minute.

## Architecture

```
pdf_search_engine/
├── pdf_search_engine.py    # Multi-source search + download
├── convert_to_markdown.py  # PDF-to-Markdown with quality validation
├── tests/                  # 35 tests of both programs
├── scholarpeer/            # The co-reviewer, a package of its own
├── pyproject.toml
├── CHANGELOG.md
└── README.md

Generated at runtime:
├── downloads/              # Downloaded PDFs
│   ├── known_papers.json     # Deduplication store
│   ├── download_log.json     # Audit trail
│   ├── search_engine.log     # Session log
│   └── conversion_log.json   # Results of convert_to_markdown.py
└── markdown/               # Converted markdown files
```

## Ecosystem

| Repo | Purpose |
|------|---------|
| [ai_style_checker](https://github.com/ksk5429/ai_style_checker) | 12-checker AI detection + fingerprinting |
| [sentence_evolver](https://github.com/ksk5429/sentence_evolver) | 10-persona sentence rewriting + A/B scoring |
| [publishing_engine](https://github.com/ksk5429/publishing_engine) | .qmd to publication DOCX (7 document types) |
| [manuscript_pipeline](https://github.com/ksk5429/manuscript_pipeline) | Orchestrator chaining the three engines above |
| **pdf_search_engine** | Academic PDF discovery + conversion (this repo) |

## License

Apache 2.0
