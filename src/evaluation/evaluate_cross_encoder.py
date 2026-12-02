"""V8: cross-encoder reranking of the existing Part 1 BM25 candidate pool.

Run: python -m src.evaluation.evaluate_cross_encoder --candidate-k 30

Writes results/v8_k30_*.csv, never overwriting V5/V6/V7 outputs.
No qrels are used in ranking, only in evaluation. All reported evaluation
remains exploratory on topics previously used during development.
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np

from src.data.trial_store import load_trials_by_id
from src.evaluation.evaluate_bm25 import load_all_qrels, load_indexed_ids
from src.evaluation.evaluate_reranking import calculate_metrics, rerank_candidates
from src.reasoning.combined_screen import combined_eligibility_screen
from src.reasoning.cross_encoder_reranker import (
    make_pairs, rerank_cross_encoder, rerank_cross_eligibility, rerank_cross_full,
)
from src.retrieval.search_bm25 import load_patient_topic, search_bm25

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TOP_K = 10


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description="TrialSense V8 cross-encoder reranking")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384,
                        help="Maximum joint token length for patient and trial")
    parser.add_argument("--max-chars", type=int, default=1800,
                        help="Maximum trial description characters before tokenizer truncation")
    parser.add_argument("--lexical-weight", type=float, default=0.4)
    parser.add_argument("--conflict-penalty", type=float, default=0.2)
    args = parser.parse_args()
    if args.candidate_k < TOP_K:
        parser.error("--candidate-k must be >= 10")
    if args.batch_size < 1 or args.max_length < 32 or args.max_chars < 100:
        parser.error("Invalid batch size, max length or max chars")
    if not 0 <= args.lexical_weight <= 1:
        parser.error("--lexical-weight must be in [0,1]")
    if not math.isfinite(args.conflict_penalty) or args.conflict_penalty < 0:
        parser.error("--conflict-penalty must be finite and >= 0")

    from sentence_transformers import CrossEncoder

    qrels = load_all_qrels()
    indexed_ids = load_indexed_ids()
    topic_ids = sorted(qrels, key=int)
    cases, needed = {}, set()
    print(f"Preparing BM25 candidates for {len(topic_ids)} topics, K={args.candidate_k}", flush=True)
    for topic_id in topic_ids:
        patient = load_patient_topic(topic_id)
        candidates, _ = search_bm25(patient, top_k=args.candidate_k)
        if len(candidates) < TOP_K:
            raise RuntimeError(f"Topic {topic_id}: fewer than {TOP_K} candidates")
        cases[topic_id] = (patient, candidates)
        needed.update(c["nct_id"] for c in candidates)

    print(f"Loading {len(needed)} unique trials via offset index...", flush=True)
    docs = load_trials_by_id(needed)

    all_pairs, offsets = [], {}
    for topic_id in topic_ids:
        patient, candidates = cases[topic_id]
        start = len(all_pairs)
        all_pairs.extend(make_pairs(patient, candidates, docs, max_chars=args.max_chars))
        offsets[topic_id] = (start, len(all_pairs))

    print(f"Loading cross-encoder: {args.model}", flush=True)
    model = CrossEncoder(args.model, device="cpu", max_length=args.max_length)
    start_time = time.perf_counter()
    scores = np.asarray(model.predict(all_pairs, batch_size=args.batch_size,
                                      show_progress_bar=True, convert_to_numpy=True), dtype=float)
    elapsed = time.perf_counter() - start_time
    if scores.shape != (len(all_pairs),) or not np.all(np.isfinite(scores)):
        raise RuntimeError(f"Expected {len(all_pairs)} finite scalar scores; got {scores.shape}")
    print(f"Cross-encoder stage: {elapsed:.2f} seconds CPU, {len(all_pairs)} pairs (model load excluded)", flush=True)

    methods = ("V1_BM25", "V4_hard", "V8_cross", "V8_cross_elig", "V8_cross_full")
    per_topic, case_rows = [], []
    for topic_id in topic_ids:
        patient, candidates = cases[topic_id]
        judgments = qrels[topic_id]
        eligible = {nct for nct, grade in judgments.items() if grade == 2 and nct in indexed_ids}
        screenings = {c["nct_id"]: combined_eligibility_screen(patient, docs[c["nct_id"]])
                      for c in candidates}
        a, b = offsets[topic_id]
        cross_scores = {c["nct_id"]: float(score)
                        for c, score in zip(candidates, scores[a:b])}
        rankings = {
            "V1_BM25": candidates,
            "V4_hard": rerank_candidates(candidates, screenings),
            "V8_cross": rerank_cross_encoder(candidates, cross_scores),
            "V8_cross_elig": rerank_cross_eligibility(
                candidates, cross_scores, screenings,
                conflict_penalty=args.conflict_penalty),
            "V8_cross_full": rerank_cross_full(
                candidates, cross_scores, screenings,
                lexical_weight=args.lexical_weight,
                conflict_penalty=args.conflict_penalty),
        }
        for method in methods:
            ranked = rankings[method]
            per_topic.append({"topic_id": topic_id, "method": method,
                              **calculate_metrics(ranked[:TOP_K], judgments, eligible)})
            if int(topic_id) in (1, 4, 22, 34, 48):
                for rank, candidate in enumerate(ranked[:TOP_K], 1):
                    nct = candidate["nct_id"]
                    case_rows.append({
                        "topic_id": topic_id, "method": method, "rank": rank,
                        "nct_id": nct, "title": docs[nct].get("title", ""),
                        "label": judgments.get(nct, "unjudged"),
                        "screening": screenings[nct]["status"],
                        "cross_score": f"{cross_scores[nct]:.7f}",
                    })
        print(f"Topic {int(topic_id):02d} complete", flush=True)

    summary = []
    for method in methods:
        subset = [r for r in per_topic if r["method"] == method]
        summary.append({
            "method": method,
            "precision_at_10": mean(subset, "precision_at_10"),
            "recall_at_10": mean(subset, "recall_at_10"),
            "ndcg_at_10": mean(subset, "ndcg_at_10"),
            "mrr_at_10": mean(subset, "rr_at_10"),
            "judgment_coverage_at_10": mean(subset, "judged_at_10") / TOP_K,
        })

    prefix = f"v8_k{args.candidate_k}"
    write_csv(RESULTS / f"{prefix}_summary.csv", summary)
    write_csv(RESULTS / f"{prefix}_per_topic.csv", per_topic)
    write_csv(RESULTS / f"{prefix}_cases.csv", case_rows)
    print("\nV8 EXPLORATORY RESULTS — reused development topics, Part 1 corpus")
    print(f"Model: {args.model}; lexical weight={args.lexical_weight}; conflict penalty={args.conflict_penalty}")
    print(f"{'Method':<17} {'P@10':>8} {'Recall@10':>11} {'nDCG@10':>10} {'MRR@10':>9} {'Judged@10':>10}")
    for row in summary:
        print(f"{row['method']:<17} {row['precision_at_10']:>8.4f} "
              f"{row['recall_at_10']:>11.4f} {row['ndcg_at_10']:>10.4f} "
              f"{row['mrr_at_10']:>9.4f} {row['judgment_coverage_at_10']:>10.1%}")
    print(f"\nSaved results/{prefix}_summary.csv, {prefix}_per_topic.csv, {prefix}_cases.csv")
    print("No held-out test set. Unjudged trials count as zero positive credit.")
    print("A detected screening conflict is not a full clinical eligibility decision.")


if __name__ == "__main__":
    main()
