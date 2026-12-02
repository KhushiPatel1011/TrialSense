"""TrialSense V8 cross-encoder ranking. No model is loaded on import.

BM25 retrieves candidates first; cross-encoder scores are subsequently used to
rerank them. Eligibility is a detected conflict only, not clinical approval.
"""
from src.reasoning.semantic_reranker import rerank_semantic, rerank_hybrid, trial_semantic_text


def make_pairs(patient, candidates, docs, max_chars=1800):
    """Build patient/trial text pairs in exact candidate order."""
    if not isinstance(patient, str) or not patient.strip():
        raise ValueError("Patient text must be nonempty")
    if max_chars < 100:
        raise ValueError("max_chars must be >= 100")
    pairs = []
    for candidate in candidates:
        nct = candidate["nct_id"]
        if nct not in docs:
            raise KeyError(f"Missing trial document: {nct}")
        pairs.append((patient, trial_semantic_text(docs[nct], max_chars=max_chars)))
    return pairs


def rerank_cross_encoder(candidates, cross_scores):
    """Pure cross-encoder ranking; delegates validation and stable ties to V6."""
    return rerank_semantic(candidates, cross_scores)


def rerank_cross_eligibility(candidates, cross_scores, screenings, conflict_penalty=0.2):
    return rerank_hybrid(candidates, cross_scores, screenings,
                         lexical_weight=0.0, conflict_penalty=conflict_penalty)


def rerank_cross_full(candidates, cross_scores, screenings,
                      lexical_weight=0.4, conflict_penalty=0.2):
    return rerank_hybrid(candidates, cross_scores, screenings,
                         lexical_weight=lexical_weight,
                         conflict_penalty=conflict_penalty)
