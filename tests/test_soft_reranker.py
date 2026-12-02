"""Unit tests for V5 without any clinical-trial downloads."""

import pytest

from src.reasoning.soft_reranker import rerank_soft


def candidates():
    return [
        {"nct_id": "A", "raw_bm25_score": -10.0},
        {"nct_id": "B", "raw_bm25_score": -9.0},
        {"nct_id": "C", "raw_bm25_score": -2.0},
    ]


def screenings():
    return {
        "A": {"status": "CONFLICT"},
        "B": {"status": "NO_DETECTED_CONFLICT"},
        "C": {"status": "INSUFFICIENT_EVIDENCE"},
    }


def test_zero_penalty_preserves_original_bm25_order():
    output = rerank_soft(candidates(), screenings(), penalty=0)
    assert [x["nct_id"] for x in output] == ["A", "B", "C"]


def test_small_penalty_preserves_highly_relevant_conflicting_candidate():
    output = rerank_soft(candidates(), screenings(), penalty=0.05)
    assert [x["nct_id"] for x in output] == ["A", "B", "C"]


def test_larger_penalty_demotes_conflict_without_losing_all_relevance():
    output = rerank_soft(candidates(), screenings(), penalty=0.2)
    assert [x["nct_id"] for x in output] == ["B", "A", "C"]


def test_large_penalty_behaves_like_v4_for_conflicts():
    output = rerank_soft(candidates(), screenings(), penalty=1.1)
    assert [x["nct_id"] for x in output] == ["B", "C", "A"]


def test_all_tied_scores_preserve_order_when_no_conflicts():
    same = [
        {"nct_id": "A", "raw_bm25_score": -2},
        {"nct_id": "B", "raw_bm25_score": -2},
    ]
    status = {key: {"status": "INSUFFICIENT_EVIDENCE"} for key in ("A", "B")}
    assert [x["nct_id"] for x in rerank_soft(same, status)] == ["A", "B"]


def test_input_is_not_mutated():
    original = candidates()
    rerank_soft(original, screenings())
    assert all("v5_final_score" not in item for item in original)


def test_missing_screening_is_not_silently_considered_safe():
    with pytest.raises(KeyError):
        rerank_soft(candidates(), {}, penalty=0.2)


def test_invalid_penalty_fails():
    with pytest.raises(ValueError):
        rerank_soft(candidates(), screenings(), penalty=-1)
    with pytest.raises(ValueError):
        rerank_soft(candidates(), screenings(), penalty=float("nan"))
