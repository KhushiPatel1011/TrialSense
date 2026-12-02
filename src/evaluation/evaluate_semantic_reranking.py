"""Evaluate V6 on the same Part 1 candidate pool as existing TrialSense.

Example:
python -m src.evaluation.evaluate_semantic_reranking --candidate-k 30

First run downloads the pretrained model from Hugging Face. Outputs new v6_*
CSVs, leaving original baselines and all V5 files untouched.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.data.trial_store import load_trials_by_id
from src.evaluation.evaluate_bm25 import load_all_qrels, load_indexed_ids
from src.evaluation.evaluate_reranking import calculate_metrics, rerank_candidates
from src.reasoning.combined_screen import combined_eligibility_screen
from src.reasoning.semantic_reranker import (
    rerank_hybrid, rerank_semantic, trial_semantic_text,
)
from src.retrieval.search_bm25 import load_patient_topic, search_bm25

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TOP_K = 10


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description="TrialSense V6 semantic reranking")
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lexical-weight", type=float, default=0.4)
    parser.add_argument("--conflict-penalty", type=float, default=0.2)
    parser.add_argument("--max-chars", type=int, default=2400)
    args = parser.parse_args()
    if args.candidate_k < TOP_K:
        parser.error("--candidate-k must be at least 10")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not 0 <= args.lexical_weight <= 1:
        parser.error("--lexical-weight must be between 0 and 1")
    if not 0 <= args.conflict_penalty <= 1:
        parser.error("--conflict-penalty must be between 0 and 1")
    if args.max_chars < 100:
        parser.error("--max-chars must be at least 100")

    # Model is deliberately loaded ONLY for the evaluation run, not for tests/import.
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise SystemExit("Install model dependency: python -m pip install sentence-transformers") from exc

    qrels = load_all_qrels()
    indexed_ids = load_indexed_ids()
    topic_ids = sorted(qrels, key=int)
    cases = {}
    needed = set()
    print(f"Preparing BM25 candidates: {len(topic_ids)} topics, K={args.candidate_k}", flush=True)
    for topic_id in topic_ids:
        patient = load_patient_topic(topic_id)
        candidates, _ = search_bm25(patient, top_k=args.candidate_k)
        if len(candidates) < TOP_K:
            raise RuntimeError(f"Too few candidates for topic {topic_id}")
        cases[topic_id] = (patient, candidates)
        needed.update(c["nct_id"] for c in candidates)

    print(f"Loading {len(needed)} unique candidate trial records via offset index...", flush=True)
    docs = load_trials_by_id(needed)
    print(f"Loading transformer: {args.model}", flush=True)
    model = SentenceTransformer(args.model, device="cpu")

    doc_ids = sorted(needed)
    texts = [trial_semantic_text(docs[nct_id], args.max_chars) for nct_id in doc_ids]
    start = time.perf_counter()
    document_vectors = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True,
                                    convert_to_numpy=True, normalize_embeddings=True)
    query_vectors = model.encode([cases[t][0] for t in topic_ids],
                                 batch_size=args.batch_size, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=True)
    embedding_seconds = time.perf_counter() - start
    doc_pos = {nct_id: i for i, nct_id in enumerate(doc_ids)}
    print(f"Embedding stage: {embedding_seconds:.2f} seconds (CPU); model download excluded.", flush=True)

    methods = ["V1_BM25", "V4_hard", "V6_semantic", "V6_hybrid"]
    per_topic, top_cases = [], []
    for topic_index, topic_id in enumerate(topic_ids):
        patient, candidates = cases[topic_id]
        judgments = qrels[topic_id]
        eligible = {nct for nct, grade in judgments.items()
                    if grade == 2 and nct in indexed_ids}
        screenings = {c["nct_id"]: combined_eligibility_screen(patient, docs[c["nct_id"]])
                      for c in candidates}
        candidate_vectors = document_vectors[[doc_pos[c["nct_id"]] for c in candidates]]
        # Both query and document vectors have unit norm.
        scores = candidate_vectors @ query_vectors[topic_index]
        similarities = {c["nct_id"]: float(scores[i]) for i, c in enumerate(candidates)}
        rankings = {
            "V1_BM25": candidates,
            "V4_hard": rerank_candidates(candidates, screenings),
            "V6_semantic": rerank_semantic(candidates, similarities),
            "V6_hybrid": rerank_hybrid(candidates, similarities, screenings,
                                       lexical_weight=args.lexical_weight,
                                       conflict_penalty=args.conflict_penalty),
        }
        for method in methods:
            ranked = rankings[method]
            metrics = calculate_metrics(ranked[:TOP_K], judgments, eligible)
            per_topic.append({"topic_id": topic_id, "method": method, **metrics})
            if int(topic_id) in (1, 22, 34):
                for rank, item in enumerate(ranked[:TOP_K], 1):
                    nct = item["nct_id"]
                    top_cases.append({"topic_id": topic_id, "method": method, "rank": rank,
                                      "nct_id": nct, "title": docs[nct].get("title", ""),
                                      "label": judgments.get(nct, "unjudged"),
                                      "screening": screenings[nct]["status"],
                                      "semantic_similarity": f"{similarities[nct]:.6f}"})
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
    RESULTS.mkdir(parents=True, exist_ok=True)
    prefix = f"v6_k{args.candidate_k}"
    write_csv(RESULTS / f"{prefix}_summary.csv", summary)
    write_csv(RESULTS / f"{prefix}_per_topic.csv", per_topic)
    write_csv(RESULTS / f"{prefix}_cases.csv", top_cases)

    print("\nEXPLORATORY RESULTS — reused development topics, Part 1 corpus")
    print(f"Model: {args.model}; lexical weight={args.lexical_weight}; conflict penalty={args.conflict_penalty}")
    print(f"{'Method':<16} {'P@10':>8} {'Recall@10':>11} {'nDCG@10':>10} {'MRR@10':>9} {'Judged@10':>10}")
    for row in summary:
        print(f"{row['method']:<16} {row['precision_at_10']:>8.4f} "
              f"{row['recall_at_10']:>11.4f} {row['ndcg_at_10']:>10.4f} "
              f"{row['mrr_at_10']:>9.4f} {row['judgment_coverage_at_10']:>10.1%}")
    print(f"\nSaved {prefix}_summary.csv, {prefix}_per_topic.csv, {prefix}_cases.csv in results/")
    print("CAUTION: no held-out evaluation; model weights are fixed presets, not selected using qrels.")
    print("Unjudged trials receive zero positive credit; 'no conflict' is NOT clinical eligibility.")


if __name__ == "__main__":
    main()
