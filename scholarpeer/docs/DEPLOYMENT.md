# Deployment

## Prerequisites

- Docker Desktop (for Qdrant + GROBID), or `SP_QDRANT_URL=file://<folder>` for a small index
  without a server (`qdrant-client` advises a server above 20,000 chunks)
- Python 3.11 to 3.14 (3.11 to 3.13 with MinerU 1.x)
- NVIDIA GPU with CUDA 12.1+ (required for MinerU + ColPali; optional for BGE-M3)
- ~30 GB free disk for model weights + corpus index

## Setup

```bash
git clone https://github.com/ksk5429/pdf_search_engine.git
cd pdf_search_engine/scholarpeer
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev]"           # or ".[mineru,colpali,dev]" with a GPU
```

The extra `lightrag` is not needed: the entity graph uses only `networkx`.

### MinerU

ScholarPeer calls the command `magic-pdf` of MinerU 1.x (last release 1.3.12, May 2025). The package
`mineru` of MinerU 2 and later has another command, which ScholarPeer does not know. Without `magic-pdf`,
or without its model weights (about 3 GB), PDFs are parsed with `pymupdf4llm`.

The download script of MinerU 1.x asks for a settings template at an address that no longer exists, and
stops. Put the template in your home folder first:

```bash
curl -L -o ~/magic-pdf.json https://github.com/opendatalab/MinerU/raw/magic_pdf-1.3.12-released/magic-pdf.template.json
curl -L -o download_models_hf.py https://github.com/opendatalab/MinerU/raw/magic_pdf-1.3.12-released/scripts/download_models_hf.py
python download_models_hf.py      # one-time
# then set "device-mode": "cuda" in ~/magic-pdf.json
```

On 25 December 2026 only the settings part of this script was tried, not the download and not MinerU itself.

## Services

```bash
docker compose up -d qdrant grobid
scholarpeer status                # confirm reachability
```

Endpoints:
- Qdrant: http://localhost:6333 (dashboard: `/dashboard`)
- GROBID: http://localhost:8070

## First-time corpus build

```bash
# 1) Parse the existing papers (PDF + MD) into data/corpus/
python scripts/ingest_corpus.py

# 2) Build the Qdrant hybrid index
python scripts/build_index.py

# 3) (Optional, GPU only) build the ColPali visual index
scholarpeer index-visual

# 4) (Optional) build the LightRAG entity-relation graph: one model call per chunk of the whole
#    corpus (20 papers with 5 chunks each took 28 minutes on 19 April 2026). A review does not use it yet.
scholarpeer graph-build --max-chunks 15
```

## Smoke test

```bash
pytest -m unit                    # unit tests — no services required
scholarpeer search "suction caisson lateral capacity sand" --top-k 5
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| The log says `mineru.backend backend=pymupdf4llm` although MinerU is installed | The command `magic-pdf` has to be found, too: activate the environment first |
| Qdrant 404 on collection | The index is missing: run `scholarpeer index`. `scripts/setup_qdrant.py` creates empty collections only |
| BGE-M3 download stuck | Set `HF_XET_HIGH_PERFORMANCE=1` and retry |
| CUDA OOM during rerank | Drop `SP_TOP_K_RERANK` (three times as many passages are scored), or set `SP_DEVICE=cpu`, which moves the embedding, rerank and ColPali models to the CPU |
| "Review failed" | The reason follows in the same line and in the log. With `SP_LLM_BACKEND=claude_code`, check that `claude` is logged in |
| Citation grounding warns | It names the citations that were not among the passages found. Correct them, or run the review again |
