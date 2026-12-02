"""V5: score-based eligibility reranking without changing V4.

SQLite FTS5's raw BM25 is smaller-is-better; invert it before
normalizing. All scores are normalized within one retrieved candidate pool.
"""

import math


def rerank_soft(candidates, screenings, penalty=0.20):
    """Return candidates in descending BM25 relevance minus conflict penalty.

    Missing screening records or missing/invalid scores are errors, not
    implicitly safe candidates. The sort is stable for score ties.
    """
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    if not candidates:
        return []

    relevance = []
    for candidate in candidates:
        score = float(candidate["raw_bm25_score"])
        if not math.isfinite(score):
            raise ValueError("BM25 scores must be finite")
        relevance.append(-score)

    low, high = min(relevance), max(relevance)
    span = high - low
    reranked = []
    for candidate, score in zip(candidates, relevance):
        status = screenings[candidate["nct_id"]]["status"]
        if status not in {
            "CONFLICT", "NO_DETECTED_CONFLICT", "INSUFFICIENT_EVIDENCE"
        }:
            raise ValueError(f"Unexpected screening status: {status}")
        normalized = (score - low) / span if span > 0 else 1.0
        conflict = int(status == "CONFLICT")
        final = normalized - penalty * conflict
        reranked.append({
            **candidate,
            "v5_relevance_score": normalized,
            "v5_penalty": penalty * conflict,
            "v5_final_score": final,
        })

    return sorted(reranked, key=lambda item: -item["v5_final_score"])
