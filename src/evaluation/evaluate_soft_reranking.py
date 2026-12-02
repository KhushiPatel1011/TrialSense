"""Evaluate V5 penalty sweep alongside unchanged V1 and V4.

Run: python -m src.evaluation.evaluate_soft_reranking --candidate-k 30
Writes independent V5 CSV files. Never overwrites the V4 CSV.
"""

import argparse
import csv
import time
from pathlib import Path

from src.evaluation.evaluate_bm25 import load_all_qrels, load_indexed_ids
from src.evaluation.evaluate_reranking import (
    calculate_metrics,
    load_documents,
    rerank_candidates,
)
from src.reasoning.combined_screen import combined_eligibility_screen
from src.reasoning.soft_reranker import rerank_soft
from src.retrieval.search_bm25 import load_patient_topic, search_bm25

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TOP_K = 10
PENALTIES = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0)
METRICS = ("precision_at_10", "recall_at_10", "ndcg_at_10", "rr_at_10", "judged_at_10")


def save_csv(path, rows):
    if not rows:
        raise ValueError("No results available to save")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description="V5 soft-penalty experiment")
    parser.add_argument("--candidate-k", type=int, default=30)
    args = parser.parse_args()
    if args.candidate_k < TOP_K:
        parser.error("--candidate-k must be at least 10")

    qrels = load_all_qrels()
    indexed_ids = load_indexed_ids()
    topic_ids = sorted(qrels, key=int)
    print(f"Preparing candidates for {len(topic_ids)} topics, K={args.candidate_k}")

    # Reuse exactly the same BM25 pool for every method and penalty.
    topics = {}
    document_ids = set()
    for topic_id in topic_ids:
        patient = load_patient_topic(topic_id)
        candidates, _ = search_bm25(patient, top_k=args.candidate_k)
        if len(candidates) < TOP_K:
            raise RuntimeError(f"Too few candidates for topic {topic_id}")
        topics[topic_id] = (patient, candidates)
        document_ids.update(item["nct_id"] for item in candidates)

    print(f"Loading {len(document_ids)} unique trial records...")
    documents = load_documents(document_ids)
    rows = []
    case_rows = []

    for topic_id in topic_ids:
        patient, candidates = topics[topic_id]
        judgments = qrels[topic_id]
        eligible_ids = {
            nct_id for nct_id, grade in judgments.items()
            if grade == 2 and nct_id in indexed_ids
        }
        start = time.perf_counter()
        screenings = {
            item["nct_id"]: combined_eligibility_screen(
                patient, documents[item["nct_id"]]
            )
            for item in candidates
        }
        screening_ms = (time.perf_counter() - start) * 1000
        rankings = {
            "V1": candidates,
            "V4": rerank_candidates(candidates, screenings),
        }
        for penalty in PENALTIES:
            rankings[f"V5_lambda_{penalty:.2f}"] = rerank_soft(
                candidates, screenings, penalty=penalty
            )

        for method, ranked in rankings.items():
            measurements = calculate_metrics(ranked[:TOP_K], judgments, eligible_ids)
            rows.append({
                "topic_id": topic_id,
                "method": method,
                **measurements,
                "screening_ms": round(screening_ms, 3),
            })
            if int(topic_id) in (1, 22, 34):
                for rank, item in enumerate(ranked[:TOP_K], start=1):
                    case_rows.append({
                        "topic_id": topic_id,
                        "method": method,
                        "rank": rank,
                        "nct_id": item["nct_id"],
                        "title": item.get("title", ""),
                        "screening_status": screenings[item["nct_id"]]["status"],
                        "trec_grade": judgments.get(item["nct_id"], "UNJUDGED"),
                        "bm25_score": item["raw_bm25_score"],
                        "v5_relevance_score": item.get("v5_relevance_score", ""),
                        "v5_final_score": item.get("v5_final_score", ""),
                    })
        print(f"Topic {int(topic_id):02d} complete")

    summary = []
    for method in ["V1", "V4"] + [f"V5_lambda_{p:.2f}" for p in PENALTIES]:
        selected = [row for row in rows if row["method"] == method]
        summary.append({
            "method": method,
            "candidate_k": args.candidate_k,
            "topics": len(selected),
            **{metric: mean(selected, metric) for metric in METRICS},
            "screening_ms": mean(selected, "screening_ms"),
        })

    prefix = f"v5_k{args.candidate_k}"
    save_csv(RESULTS / f"{prefix}_summary.csv", summary)
    save_csv(RESULTS / f"{prefix}_per_topic.csv", rows)
    save_csv(RESULTS / f"{prefix}_cases.csv", case_rows)

    print("\nEXPLORATORY RESULTS — reused development topics, Part 1 corpus")
    print(f"{'Method':<19} {'P@10':>8} {'Recall@10':>11} {'nDCG@10':>10} {'MRR@10':>9}")
    for row in summary:
        print(
            f"{row['method']:<19} {row['precision_at_10']:>8.4f} "
            f"{row['recall_at_10']:>11.4f} {row['ndcg_at_10']:>10.4f} "
            f"{row['rr_at_10']:>9.4f}"
        )
    print(f"\nSaved results/{prefix}_summary.csv")
    print(f"Saved results/{prefix}_per_topic.csv")
    print(f"Saved results/{prefix}_cases.csv")
    print("Do not choose lambda based on these topics and claim held-out performance.")


if __name__ == "__main__":
    main()
