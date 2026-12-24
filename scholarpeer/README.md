# ScholarPeer

> Citation-grounded AI co-reviewer. MARG-style multi-agent RAG over a locally-parsed scientific corpus.

Builds on the blueprint in [`../A blueprint for an AI co-reviewer.md`](../A%20blueprint%20for%20an%20AI%20co-reviewer.md).

## Status

| | |
|---|---|
| Stage | Alpha, version 0.1.0 of April 2026. |
| Run with the real models | On 19 April 2026, according to the commit messages: 1,947 Markdown papers ingested, 135,754 chunks indexed and searched, one published paper reviewed through Claude Code (29 comments in 9 minutes). |
| Works today | 82 unit tests with stand-ins for Qdrant and the models. PDFs are parsed without MinerU and GROBID. Index and search work in an embedded Qdrant with stand-in embeddings. |
| Not yet | A review does not use OpenAlex, Semantic Scholar, the page images or the entity graph, although their code is here. The corrections of December 2026 were not tried with the real models. |
| Last checked | 25 Dec 2026, by an AI agent (Claude, the embedding models, MinerU, GROBID and a Qdrant server were not run); no person has checked this |

## What it does

Given a paper (PDF or Markdown), ScholarPeer writes a structured peer review. It searches a
local corpus for related passages, and five specialists comment on the paper with these passages
as their sources. At the end every citation key (`SP:...`, `OA:...`, `S2:...`, `DOI:...`) is compared
with the passages that were found. This finds invented keys, not references written in words or as a
link, and it does not tell whether a passage supports the comment that cites it.

```
Input paper
    v
Ingest (GROBID for the metadata, MinerU 1.x or pymupdf4llm for the text)
    v
Index (Qdrant: dense + BM25)
    v
Retrieve (hybrid search in the local corpus, reranked)
    v
Reason (5 Sonnet specialists)
    |    - novelty   - methodology   - clarity
    |    - reproducibility   - related-work
    v
Synthesize (OpenScholar-style self-feedback, Haiku formatting, citation check)
    v
Structured review with [SP:xxx] citations
```

The corpus, the index and the embedding models stay on your computer. Claude gets the title, the
abstract, up to 4,000 characters of one section per specialist, and the passages found. GROBID,
when it runs, looks up the title and the references of the paper at CrossRef. `graph-build` sends
the text of up to 20 chunks of every paper in the corpus to Claude (`--max-chunks`).

## Quick start

### 1. Infrastructure (Docker)

```bash
cd scholarpeer
docker compose up -d qdrant grobid
# Qdrant -> http://localhost:6333 (dashboard :6333/dashboard)
# GROBID -> http://localhost:8070
```

Both can be left out. `SP_QDRANT_URL=file://<folder>` in `.env` keeps a small index in a folder
(`qdrant-client` advises a server above 20,000 chunks). Without GROBID, the title of a PDF comes from
its file name, and its abstract, authors and references are missing.

### 2. Python environment

```bash
# Python 3.11 to 3.14 (on 3.15, FlagEmbedding needs lz4, which had no wheel on 25 Dec 2026);
# PDFs are parsed with pymupdf4llm
pip install -e ".[dev]"

# With MinerU 1.x and ColPali: Python 3.11 to 3.13 and a GPU (CUDA 12.1+)
pip install -e ".[mineru,colpali,dev]"
```

MinerU also needs its model weights, see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

### 3. Configure

```bash
cp .env.example .env
# edit .env: SP_CORPUS_DIR, SP_PDF_DIR; SP_DEVICE=cpu without a GPU;
# optional OPENALEX_API_KEY; ANTHROPIC_API_KEY only with SP_LLM_BACKEND=anthropic
```

By default the models are called through Claude Code and its login on this computer.

### 4. Run

```bash
# Ingest existing PDF corpus (one-time)
scholarpeer ingest --pdf-dir "path/to/pdfs" \
                   --out-dir data/corpus

# Or the Markdown files that convert_to_markdown.py wrote. Keep a paper in one of the two
# folders only: without --pdf-dir or --md-dir, SP_PDF_DIR or SP_CORPUS_DIR is read as well.
scholarpeer ingest --md-dir ../markdown --out-dir data/corpus

# Build indices (one-time per corpus)
scholarpeer index --corpus data/corpus --collection sp_dense

# Query the corpus
scholarpeer search "suction caisson lateral capacity sand" --top-k 10

# Full co-review of a target paper: writes review.md, and the comments as review.json
scholarpeer review "path/to/target.pdf" --output review.md
```

The recommendation in `review.json` is counted from the severities of the comments. When one or more of the
five specialists returned no comment, it starts with "none" and names them, and the command warns. The
formatter, a model, writes the one in `review.md`. If the two differ, `review.json` is right.

The reviewed paper is stored in `data/corpus`, too. If you index it, its own passages count as sources in
its next review.

## Phases implemented

| Phase | Layer | Status |
|-------|-------|--------|
| P1 | Ingest (GROBID + MinerU) | working, also without the two: Markdown files, and PDFs with pymupdf4llm |
| P2 | Index (Qdrant dense + BM25 hybrid) | working |
| P3 | Agents (Leader + 5 specialists) | working with the local corpus. The leader is plain code and calls no model yet |
| P4 | Visual retrieval (ColPali) | index and search exist (GPU required), a review does not use them |
| P5 | LightRAG graph | can be built, a review does not use it |
| P5 | OpenScholar self-feedback | a critic asks for missing evidence and the corpus is searched again, but the specialists do not see the new passages. `--no-self-feedback` saves up to two model calls and leaves the comments the same |

These states are from April 2026. On 25 December 2026 only the unit tests (82 pass without torch
or GPU), the parsing without MinerU and an index with stand-in embeddings were run; the services,
the GPU layers and the agents were not.

## Benchmarks targeted

This repository has no code or results for them yet.

- **ScholarQABench** — literature synthesis correctness & citation accuracy.
- **ViDoRe V3** — visual document retrieval (26k pages, 3,099 queries, 6 langs).
- **OmniDocBench v1.6** — PDF parsing quality (MinerU 2.5-Pro scored 95.69).

## Configuration reference

| Env var | Default | Meaning |
|---------|---------|---------|
| `SP_LLM_BACKEND` | `claude_code` | `claude_code` (local `claude` CLI login, no API key) or `anthropic` (paid API) |
| `ANTHROPIC_API_KEY` | (none) | Required only with `SP_LLM_BACKEND=anthropic` |
| `OPENALEX_API_KEY` | (none) | Optional free OpenAlex key; without it OpenAlex allows $0.10/day shared per network |
| `POLITE_EMAIL` | (none) | Not used since OpenAlex dropped its email pool (2026) |
| `SP_SPECIALIST_MODEL` | `claude-sonnet-5-6` | Specialists and critic. With `claude_code` only the family (Opus, Sonnet, Haiku) is passed on, and Claude Code chooses the version |
| `SP_FORMATTER_MODEL` | `claude-haiku-5-5` | Formatter and entity graph, same rule |
| `SP_CORPUS_DIR` | `F:/TREE_OF_THOUGHT/PHD/papers/literature_review` | Parsed Markdown corpus. The default is the author's folder, set your own |
| `SP_PDF_DIR` | `F:/TREE_OF_THOUGHT/PHD/papers/new_pdf` | Source PDFs, set your own folder |
| `SP_QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint, or `file://<folder>` without a server |
| `SP_GROBID_URL` | `http://localhost:8070` | GROBID endpoint |
| `SP_DENSE_MODEL` | `BAAI/bge-m3` | Dense embedding model (1024-dim) |
| `SP_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder reranker |
| `SP_DEVICE` | `cuda` | `cuda` / `cpu` / `mps` for the embedding, rerank and ColPali models |

All settings are in [`src/scholarpeer/config.py`](src/scholarpeer/config.py). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for detailed dataflow.

## License

Apache-2.0
