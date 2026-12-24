"""Unit test for the reranker with a stand-in for ``FlagEmbedding``."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from scholarpeer.retrieve.rerank import CrossEncoderReranker
from scholarpeer.schemas.retrieval import Chunk, RetrievalHit


class FlagReranker:
    """Like FlagEmbedding 1.4.2: arguments that it does not know are ignored."""

    def __init__(self, model_name_or_path, use_fp16=False, devices=None, **kwargs):
        self.devices = devices

    def compute_score(self, sentence_pairs, normalize=False):
        return [float(len(passage)) for _, passage in sentence_pairs]


@pytest.mark.unit
def test_reranker_uses_the_configured_device(monkeypatch):
    module = ModuleType("FlagEmbedding")
    module.FlagReranker = FlagReranker
    monkeypatch.setitem(sys.modules, "FlagEmbedding", module)
    hits = [
        RetrievalHit(
            chunk=Chunk(
                chunk_id=f"chunk{i:07d}",
                paper_id="0123456789ab",
                text=text,
                token_count=1,
                order_in_paper=i,
            ),
            score=0.5,
            rank=i,
            retriever="fused",
        )
        for i, text in enumerate(["short", "a longer passage"])
    ]
    reranker = CrossEncoderReranker(device="cpu")
    ranked = reranker.rerank("scour", hits)
    assert reranker._model.devices == "cpu"
    assert [(h.chunk.text, h.rank) for h in ranked] == [("a longer passage", 0), ("short", 1)]
