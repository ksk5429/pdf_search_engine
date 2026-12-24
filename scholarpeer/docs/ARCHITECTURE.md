# ScholarPeer Architecture

5-layer system derived from the blueprint [`../../A blueprint for an AI co-reviewer.md`](../../A%20blueprint%20for%20an%20AI%20co-reviewer.md).
Parts marked with `*` exist and can be called from Python, but `scholarpeer review` does not use them yet.

```
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ Layer 5 — SYNTHESIZE                                                     │
 │   OpenScholar self-feedback loop -> Haiku formatter -> citation check    │
 └────────────────────────────────▲─────────────────────────────────────────┘
                                  │
 ┌────────────────────────────────┴─────────────────────────────────────────┐
 │ Layer 4 — REASON (Claude Agent SDK)                                      │
 │                                                                          │
 │   Leader (plain code, calls no model yet)                                │
 │     ├─ plan retrieval queries                                            │
 │     ├─ fan out 5 Sonnet specialists (parallel by default):               │
 │     │     novelty | methodology | clarity | reproducibility | related_work │
 │     └─ aggregate grounded ReviewerComment[]                              │
 └────────────────────────────────▲─────────────────────────────────────────┘
                                  │
 ┌────────────────────────────────┴─────────────────────────────────────────┐
 │ Layer 3 — RETRIEVE                                                       │
 │                                                                          │
 │   HybridRetriever ──► dense (BGE-M3) + sparse (BM25) + RRF + BGE-rerank │
 │   * ColPaliIndexer ──► page-image late-interaction MAX_SIM               │
 │   * OpenAlex / Semantic Scholar ──► external prior art + citation graph  │
 │   * LightRAG traverser ──► PPR multi-hop over entity-relation graph      │
 └────────────────────────────────▲─────────────────────────────────────────┘
                                  │
 ┌────────────────────────────────┴─────────────────────────────────────────┐
 │ Layer 2 — INDEX (Qdrant, self-hosted via Docker)                         │
 │                                                                          │
 │   sp_dense       : dense cosine + BM25 sparse, binary quantization       │
 │   * sp_colpali   : multi-vector MAX_SIM (ColQwen2.5)                     │
 │   * lightrag.pkl : NetworkX MultiDiGraph (entity-relation triples)       │
 └────────────────────────────────▲─────────────────────────────────────────┘
                                  │
 ┌────────────────────────────────┴─────────────────────────────────────────┐
 │ Layer 1 — INGEST                                                         │
 │                                                                          │
 │   PDF ─► GROBID (metadata, references) + MinerU 1.x / pymupdf4llm (body) │
 │   Markdown ─► MarkdownIngester (heuristic metadata)                      │
 └──────────────────────────────────────────────────────────────────────────┘
```

## Data contracts

| Producer | Output | Consumer |
|----------|--------|----------|
| Ingest   | `Paper` (json) + raw Markdown + sections.json | Index, Agents |
| Index    | `sp_dense` / `sp_colpali` collections | Retrieve |
| Retrieve | `RetrievalHit` + `RetrievalLog` | Agents, Grounding |
| Agents   | `Review` with `ReviewerComment[]` | Synthesize, Grounding |
| Synthesize | final Markdown review | user |

All schemas live in [`src/scholarpeer/schemas/`](../src/scholarpeer/schemas). Schemas are Pydantic v2, frozen where possible.

## Citation grounding

Every `[SOURCE:id]` in the comments and in the finished text is verified against the session's
`RetrievalLog` by [`scholarpeer.eval.citation_grounding.verify_grounding`](../src/scholarpeer/eval/citation_grounding.py).
If any citation is ungrounded, the command names it in a warning. The review is still written, so
correct it or run the command again. The check compares citation keys. It does not test whether a
passage supports the comment.

It backs up the instructions to the specialists, which ask for a citation with every
comment except praise. The blueprint names a rate of 78–90% invented citations for
models that answer without a search.

## Model routing

| Role | Default model | Rationale |
|------|---------------|-----------|
| Leader / planner | `claude-opus-5-6` | Long-horizon review strategy. Not called yet, only written into the review's JSON |
| Specialists, self-feedback critic | `claude-sonnet-5-6` | Fast per-section analysis |
| Formatter / graph extractor | `claude-haiku-5-5` | Cheap polish + triple extraction |

Override via `SP_LEADER_MODEL`, `SP_SPECIALIST_MODEL`, `SP_FORMATTER_MODEL`. With the default
`SP_LLM_BACKEND=claude_code` only the family (`opus`, `sonnet`, `haiku`) reaches Claude Code, which
chooses the version. With `SP_LLM_BACKEND=anthropic` the exact ID is used.

## Failure modes we've thought about

1. **MinerU unavailable, or unable to parse a PDF** — falls back to `pymupdf4llm`
   (CPU-only), quality drops but pipeline continues.
2. **GROBID unavailable** — the title of a PDF comes from its file name; abstract, authors,
   year and references stay empty. Markdown files never need GROBID: title, author and year
   come from the file name, the abstract from the text.
3. **Qdrant connection lost** — indexing fails loudly; retrieval raises an error of
   `qdrant-client` rather than returning empty results silently.
4. **A specialist crashes** — other specialists continue (per-future try/except in
   `LeaderAgent._dispatch_specialists`), and the summary names the roles without comments.
   The recommendation is then "none: the review is incomplete, ...", and the command warns.
   If none of them returns a comment, the command stops with exit code 1 and writes no review.
5. **The formatter fails** — the comments are already saved as JSON next to the output file.
6. **Self-feedback** — bounded by `self_feedback_rounds` (default 2). It only adds passages to the
   `RetrievalLog`; the specialists are not asked again.
