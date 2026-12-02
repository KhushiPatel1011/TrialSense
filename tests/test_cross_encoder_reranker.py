"""V8 pure-logic tests; no model download or dataset needed."""
import pytest

from src.reasoning.cross_encoder_reranker import (
    make_pairs, rerank_cross_encoder, rerank_cross_eligibility, rerank_cross_full,
)


def candidates():
    return [
        {"nct_id": "a", "raw_bm25_score": -10.0},
        {"nct_id": "b", "raw_bm25_score": -5.0},
        {"nct_id": "c", "raw_bm25_score": -1.0},
    ]


def screenings():
    return {"a": {"status": "CONFLICT"},
            "b": {"status": "NO_DETECTED_CONFLICT"},
            "c": {"status": "INSUFFICIENT_EVIDENCE"}}


def ids(ranked):
    return [r["nct_id"] for r in ranked]


def test_pairs_preserve_candidate_order():
    docs = {"a": {"title": "A"}, "b": {"title": "B"}, "c": {"title": "C"}}
    pairs = make_pairs("patient", candidates(), docs)
    assert [pair[1] for pair in pairs] == ["Title: A", "Title: B", "Title: C"]
    assert all(pair[0] == "patient" for pair in pairs)


def test_missing_document_raises():
    with pytest.raises(KeyError):
        make_pairs("patient", candidates(), {"a": {"title": "A"}})


def test_empty_patient_raises():
    with pytest.raises(ValueError):
        make_pairs(" ", [], {})


def test_cross_only_uses_model_score():
    assert ids(rerank_cross_encoder(candidates(), {"a": 1, "b": 3, "c": 2})) == ["b", "c", "a"]


def test_cross_only_stable_for_ties():
    assert ids(rerank_cross_encoder(candidates(), {"a": 1, "b": 1, "c": 1})) == ["a", "b", "c"]


def test_eligibility_demotes_conflict():
    vals = {"a": .9, "b": .8, "c": .1}
    assert ids(rerank_cross_eligibility(candidates(), vals, screenings(), conflict_penalty=.5))[0] == "b"


def test_full_lexical_weight_can_change_order():
    vals = {"a": .1, "b": .8, "c": .9}
    ranked = rerank_cross_full(candidates(), vals, screenings(), lexical_weight=1,
                               conflict_penalty=0)
    assert ids(ranked) == ["a", "b", "c"]


def test_missing_screening_raises():
    with pytest.raises(KeyError):
        rerank_cross_eligibility(candidates(), {"a": 1, "b": 2, "c": 3}, {})


def test_rejects_invalid_weight():
    with pytest.raises(ValueError):
        rerank_cross_full(candidates(), {"a": 1, "b": 2, "c": 3}, screenings(), lexical_weight=1.5)


def test_no_input_mutation():
    items = candidates()
    original = [dict(c) for c in items]
    rerank_cross_full(items, {"a": 2, "b": 3, "c": 1}, screenings())
    assert items == original
