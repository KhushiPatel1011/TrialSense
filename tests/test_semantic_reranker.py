"""Pure unit tests: require neither model downloads nor trial data."""
import pytest

from src.reasoning.semantic_reranker import (
    minmax, rerank_hybrid, rerank_semantic, trial_semantic_text,
)


def candidates():
    return [
        {"nct_id": "A", "raw_bm25_score": -8.0},
        {"nct_id": "B", "raw_bm25_score": -4.0},
        {"nct_id": "C", "raw_bm25_score": -1.0},
    ]


def screenings():
    return {"A": {"status": "CONFLICT"}, "B": {"status": "NO_DETECTED_CONFLICT"},
            "C": {"status": "INSUFFICIENT_EVIDENCE"}}


def test_semantic_ranking_uses_similarity():
    ranked = rerank_semantic(candidates(), {"A": 0.1, "B": 0.9, "C": 0.2})
    assert [x["nct_id"] for x in ranked] == ["B", "C", "A"]


def test_hybrid_soft_penalty_can_preserve_high_relevance():
    ranked = rerank_hybrid(candidates(), {"A": 0.9, "B": 0.5, "C": 0.1},
                           screenings(), lexical_weight=0.4, conflict_penalty=0.2)
    assert ranked[0]["nct_id"] == "A"


def test_larger_penalty_demotes_explicit_conflict():
    ranked = rerank_hybrid(candidates(), {"A": 0.9, "B": 0.5, "C": 0.1},
                           screenings(), lexical_weight=0.4, conflict_penalty=0.8)
    assert ranked[0]["nct_id"] == "B"


def test_missing_screening_fails_closed():
    with pytest.raises(KeyError):
        rerank_hybrid(candidates(), {"A": 0.1, "B": 0.2, "C": 0.3},
                      {"A": {"status": "CONFLICT"}})


def test_does_not_mutate_candidates():
    original = candidates()
    rerank_semantic(original, {"A": 0.0, "B": 0.3, "C": 0.2})
    assert all("hybrid_score" not in item for item in original)


def test_tied_scores_are_stable():
    ranked = rerank_semantic(candidates(), {"A": 0.2, "B": 0.2, "C": 0.2})
    assert [x["nct_id"] for x in ranked] == ["A", "B", "C"]


def test_invalid_weights_fail():
    with pytest.raises(ValueError):
        rerank_hybrid(candidates(), {"A": 0.1, "B": 0.2, "C": 0.3},
                      screenings(), lexical_weight=1.5)


def test_trial_text_contains_clinical_fields():
    text = trial_semantic_text({"title": "Elbow trial", "conditions": ["Epicondylitis"],
                                "brief_summary": "Physical therapy study"})
    assert "Elbow trial" in text and "Epicondylitis" in text and "Physical therapy" in text


def test_minmax_equal_scores_zero():
    assert minmax([5, 5, 5]) == [0.0, 0.0, 0.0]
