# Changelog

## Unreleased

The current Claude models, the room for thinking in `max_tokens`, the OpenAlex key, ColPali in bfloat16 and the
GROBID container that starts again are listed in the [changelog of the repository](../CHANGELOG.md).

### Added
- 25 December 2026: 59 unit tests, 82 in all. They need no service, key or model
- 19 April 2026: model calls go through `scholarpeer.llm`. `SP_LLM_BACKEND` chooses the login of Claude Code
  (`claude_code`, the default) or the paid API (`anthropic`)
- 19 April 2026: `scripts/build_visual_index.py` for long runs. It skips papers that are already indexed

### Changed
- `scholarpeer review` ends with exit code 1 and writes no review when no specialist answered or the formatter
  failed. Before, it recommended "accept" when every specialist had failed
- When only some specialists answered, the recommendation is "none" with the names of the missing ones
- The comments are saved as JSON before the formatter runs, and the summary names specialists without comments
- `scholarpeer review` warns when no passage was found, and it stops for a paper with hardly any text (a scanned
  PDF). It refuses `--output x.json`, because the comments get this name
- `scholarpeer ingest` ends with an error when it finds no file, or when the folder of an option does not exist
- `scholarpeer graph-build` saves the graph when a call fails, and skips the chunks that are in it already
- `claude-agent-sdk` 0.1.46 and `FlagEmbedding` 1.3.2 or later are required
- Page images are made with PyMuPDF, so poppler is not needed (19 April 2026)

### Fixed
- The citation check compared with an empty list, so every review ended with a warning. It now reads the passages
  of the review, checks the finished text, too, and names the citations it did not find
- A refused or cut answer of a model counts as no answer, so it no longer looks like a complete review
- A failed run of Claude Code ("limit reached") is an error. Its message was taken as the answer
- The Claude Code backend switches the tools of Claude Code off
- `SP_LLM_BACKEND` is read from `.env`, not only from the environment
- A comment is kept when the model writes "Critical" with a capital letter, or null for the citations. An
  unknown severity such as "fatal" counts as major
- `scholarpeer graph-build` stops when it cannot read the graph. It wrote a new graph over the old one
- An error of the database in the self-feedback step no longer costs the finished comments
- MinerU: the output of `magic-pdf` 1.x is read, and `pymupdf4llm` takes over when it cannot parse a PDF. The
  files of another PDF with the same name are no longer read
- PDFs are parsed one at a time, because PyMuPDF does not support threads
- `scholarpeer index-visual` counts pages and shows errors. It stopped after the first PDF
- `PAPER.PDF` is found on Linux, too
- `scholarpeer status` knows the index in a folder (`SP_QDRANT_URL=file://<folder>`)
- `SP_DEVICE` reaches the reranker
- `pyproject.toml` names the packages that the code imports
- The documents describe what a review uses today, and how to get the weights of MinerU 1.x

## 0.1.0 — 2026-04-19

Initial scaffold following the blueprint
"A blueprint for an AI co-reviewer" (April 2026).

### Added — 5-layer architecture

- **Layer 1 — Ingest** (`scholarpeer.ingest`)
  - `GrobidClient` for metadata + references via local GROBID service
  - `MinerUParser` — MinerU 2.5-Pro primary, pymupdf4llm fallback
  - `MarkdownIngester` — reuse existing `literature_review/*.md` corpus
  - `IngestPipeline` — dual-backend orchestration, writes paired `.md` + `.json`

- **Layer 2 — Index** (`scholarpeer.index`)
  - `SectionChunker` — token-aware, section-respecting, tiktoken-measured
  - `DenseEmbedder` — BGE-M3 (1024-dim, multilingual)
  - `SparseEmbedder` — FastEmbed BM25 via Qdrant
  - `QdrantStore` — hybrid + ColPali collections, binary quantization, `sp_` prefix guard
  - `ColPaliIndexer` — ColQwen2.5 multi-vector late-interaction

- **Layer 3 — Retrieve** (`scholarpeer.retrieve`)
  - `HybridRetriever` — dense + sparse + RRF + cross-encoder rerank
  - `ColPaliRetriever` — byaldi-backed visual retrieval
  - `OpenAlexClient` / `SemanticScholarClient` — external citation graph
  - `reciprocal_rank_fusion` — score-free RRF (k=60 default)

- **Layer 4 — Reason** (`scholarpeer.agents`)
  - `LeaderAgent` (Opus) — plans retrieval, dispatches specialists, aggregates
  - Five MARG-style specialists (Sonnet):
    `novelty`, `methodology`, `clarity`, `reproducibility`, `related_work`
  - Parallel dispatch via `concurrent.futures.ThreadPoolExecutor`

- **Layer 5 — Synthesize** (`scholarpeer.synthesize`)
  - `SelfFeedbackLoop` — OpenScholar-style critic + targeted retrieval
  - `ReviewFormatter` (Haiku) — final Markdown polish, citation-preserving

- **LightRAG graph layer** (`scholarpeer.graph`)
  - `EntityRelationExtractor` — Haiku-based triple extraction (~$0.15/doc)
  - `GraphStore` — NetworkX MultiDiGraph, pickle-persisted
  - `GraphTraverser` — personalized PageRank + multi-hop BFS

- **Evaluation** (`scholarpeer.eval`)
  - `verify_grounding` — hard check that every `[SOURCE:id]` exists in `RetrievalLog`

- **Infrastructure**
  - `docker-compose.yml` — self-hosted Qdrant 1.12 + GROBID 0.8
  - `CLAUDE.md` — project conventions (<300 lines, progressive disclosure)
  - Pydantic v2 schemas with frozen models where applicable
  - Typer CLI (`scholarpeer {ingest,index,search,review,graph-build,status}`)
  - 6 unit test files (schemas, fusion, chunker, grounding, hashing, markdown ingest)
  - 1 integration test (Qdrant round-trip)

### Notes

- BGE-M3 + ColPali require CUDA GPU for realistic throughput.
- MinerU weights must be installed separately via `magic-pdf --install-models`.
- `POLITE_EMAIL` is required for OpenAlex / Unpaywall polite-pool access.
