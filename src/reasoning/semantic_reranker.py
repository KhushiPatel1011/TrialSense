"""V6 semantic and eligibility-aware reranking; no changes to V1/V4/V5.

Uses sentence embeddings for BM25-generated candidate trials. No TREC labels
are used during ranking. This module does not load neural models on import.
"""

import math


def trial_semantic_text(trial, max_chars=2400):
    """Build a compact, deterministic text representation for a trial."""
    if max_chars < 100:
        raise ValueError("max_chars must be >= 100")
    conditions = trial.get("conditions") or []
    if isinstance(conditions, str):
        conditions = [conditions]
    fields = [
        ("Title", trial.get("title") or ""),
        ("Conditions", "; ".join(str(x) for x in conditions if x)),
        ("Summary", trial.get("brief_summary") or ""),
    ]
    text = "\n".join(f"{label}: {value}" for label, value in fields if value)
    return text[:max_chars] or "No trial description available"


def minmax(values):
    """Normalize finite scores; equal scores get zero to avoid phantom signal."""
    if not values:
        return []
    values = [float(v) for v in values]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("Scores must be finite")
    low, high = min(values), max(values)
    if high == low:
        return [0.0] * len(values)
    return [(x - low) / (high - low) for x in values]


def rerank_semantic(candidates, similarities):
    """Sort by semantic cosine similarity, stable for ties."""
    return _rerank(candidates, similarities, screenings=None, lexical_weight=0.0,
                   conflict_penalty=0.0)


def rerank_hybrid(candidates, similarities, screenings, lexical_weight=0.4,
                  conflict_penalty=0.2):
    """Score = lexical_weight*BM25 + (1-lexical_weight)*semantic - conflict_penalty*conflict.

    Each score is min/max normalized within the SAME BM25 candidate set.
    Unknown eligibility is not considered clinically safe or fully eligible.
    """
    if screenings is None:
        raise ValueError("screenings required for hybrid")
    return _rerank(candidates, similarities, screenings, lexical_weight, conflict_penalty)


def _rerank(candidates, similarities, screenings, lexical_weight, conflict_penalty):
    if not 0 <= lexical_weight <= 1:
        raise ValueError("lexical_weight must be between 0 and 1")
    if not math.isfinite(conflict_penalty) or conflict_penalty < 0:
        raise ValueError("conflict_penalty must be finite and nonnegative")
    if not candidates:
        return []
    ids = [c["nct_id"] for c in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidate IDs")
    try:
        semantic_raw = [similarities[nct_id] for nct_id in ids]
    except KeyError as exc:
        raise KeyError(f"Missing semantic score for trial {exc.args[0]}") from exc
    sem = minmax(semantic_raw)
    # SQLite FTS5 returns lower-is-better BM25 values, so negate.
    lexical = minmax([-float(c["raw_bm25_score"]) for c in candidates])
    scored = []
    for i, candidate in enumerate(candidates):
        status = None
        if screenings is not None:
            if ids[i] not in screenings:
                raise KeyError(f"Missing screening for {ids[i]}")
            status = screenings[ids[i]].get("status")
            if status not in {"CONFLICT", "NO_DETECTED_CONFLICT", "INSUFFICIENT_EVIDENCE"}:
                raise ValueError(f"Unsupported screening status for {ids[i]}: {status}")
        score = ((1 - lexical_weight) * sem[i] + lexical_weight * lexical[i]
                 - conflict_penalty * (status == "CONFLICT"))
        item = dict(candidate)
        item.update(semantic_score=float(semantic_raw[i]), hybrid_score=score,
                    screening_status=status)
        scored.append(item)
    return sorted(scored, key=lambda item: -item["hybrid_score"])
