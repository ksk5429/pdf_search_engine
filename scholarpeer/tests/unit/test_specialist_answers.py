"""Unit tests for reading the answers of the specialists."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scholarpeer.agents.base import SpecialistInput
from scholarpeer.agents.specialists.methodology import MethodologySpecialist
from scholarpeer.schemas.paper import Paper
from scholarpeer.schemas.retrieval import RetrievalLog


def read(answer: str):
    backend = SimpleNamespace(name="stand-in", complete=lambda **_: answer)
    paper = Paper(paper_id=Paper.make_id(title="t"), title="t")
    inp = SpecialistInput(target=paper, focus="", retrieval_log=RetrievalLog(session_id="s"))
    return MethodologySpecialist(backend=backend).review(inp)


@pytest.mark.unit
@pytest.mark.parametrize(
    "slip",
    [
        {"severity": "Critical"},
        {"evidence_citations": None},
        {"evidence_citations": "SP:0123456789ab"},
        {"section_ref": 3.2},
        {"confidence": "high"},
        {"confidence": 85},
        {"confidence": None},
    ],
)
def test_a_slip_in_the_format_does_not_cost_the_comment(slip):
    item = {"severity": "critical", "comment": "The load is never measured."} | slip
    (comment,) = read(json.dumps([item]))
    assert comment.severity.value == "critical"
    assert comment.confidence == 0.7
    assert comment.evidence_citations in ((), ("SP:0123456789ab",))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("word", "severity"),
    [("Fatal", "major"), ("moderate", "major"), (" Strength ", "strength"), (None, "minor")],
)
def test_an_unknown_severity_counts_as_major(word, severity):
    (comment,) = read(json.dumps([{"severity": word, "comment": "The load is never measured."}]))
    assert comment.severity.value == severity


@pytest.mark.unit
def test_one_bad_item_does_not_cost_the_others():
    good = {"severity": "minor", "comment": "The units are missing."}
    comments = read("Here it is: " + json.dumps([{"severity": "minor"}, "text", good]))
    assert [c.comment for c in comments] == ["The units are missing."]
