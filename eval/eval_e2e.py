"""End-to-end RAG evaluation (citations, LLM faithfulness judge, latency, cost/100 queries, and 20-row human grading export)."""

import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Dict, List

from src.config import EVAL_DATASET_PATH, EVAL_RESULTS_DIR, HUMAN_GRADING_PATH
from src.generator import AssessmentRAGPipeline
from src.judge import FaithfulnessJudge
from src.retriever import RetrievalMode


def export_human_grading_csv(
    records: List[Dict[str, Any]],
    out_path: Path = HUMAN_GRADING_PATH,
    sample_size: int = 20,
    seed: int = 42,
) -> Path:
    """Export a stratified 20-sample subset with blank human grading columns."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_cat.setdefault(rec.get("category", "general"), []).append(rec)

    selected: List[Dict[str, Any]] = []
    categories = sorted(by_cat.keys())
    # Round-robin stratified sampling across categories
    pools = {cat: rng.sample(items, len(items)) for cat, items in by_cat.items()}
    while len(selected) < min(sample_size, len(records)):
        added_any = False
        for cat in categories:
            if pools[cat] and len(selected) < sample_size:
                selected.append(pools[cat].pop())
                added_any = True
        if not added_any:
            break

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "category",
        "question",
        "reference_answer",
        "cited_chunks_text",
        "model_answer",
        "judge_faithful",
        "judge_score",
        "judge_rationale",
        "human_faithful",
        "human_correctness",
        "human_notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in selected:
            chunks_txt = " | ".join(
                f"[{c['chunk_id']}] {c['text'][:180]}" for c in r["retrieved_chunks"]
            )
            writer.writerow(
                {
                    "id": r["id"],
                    "category": r.get("category", ""),
                    "question": r["question"],
                    "reference_answer": r.get("reference_answer", ""),
                    "cited_chunks_text": chunks_txt,
                    "model_answer": r["answer"],
                    "judge_faithful": int(bool(r["judgment"]["faithful"])),
                    "judge_score": r["judgment"]["faithfulness_score"],
                    "judge_rationale": r["judgment"]["rationale"],
                    "human_faithful": "",
                    "human_correctness": "",
                    "human_notes": "",
                }
            )
    return out_path


def run_e2e_eval(
    dataset_path: Path = EVAL_DATASET_PATH,
    out_dir: Path = EVAL_RESULTS_DIR,
    human_csv_path: Path = HUMAN_GRADING_PATH,
    mode: RetrievalMode = "hybrid_rerank",
    limit: int = 0,
    sleep_sec: float = 1.5,
) -> Dict[str, Any]:
    dataset = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit > 0:
        dataset = dataset[:limit]

    pipeline = AssessmentRAGPipeline()
    pipeline.retriever.warmup(include_reranker=(mode == "hybrid_rerank"))
    judge = FaithfulnessJudge()

    records: List[Dict[str, Any]] = []
    for idx, row in enumerate(dataset, start=1):
        gen = pipeline.answer_eval_question(row["question"], mode=mode)
        judgment = judge.evaluate(row["question"], gen["retrieved_chunks"], gen["answer"])
        rec = {
            "id": row["id"],
            "category": row.get("category", ""),
            "reference_answer": row.get("reference_answer", ""),
            **gen,
            "judgment": judgment.to_dict(),
        }
        records.append(rec)
        print(
            f"[{idx}/{len(dataset)}] {row['id']} | faithful={judgment.faithful} "
            f"| cit_valid={gen['citation_validity_pct']}% | {gen['total_ms']}ms"
        )
        if sleep_sec > 0 and idx < len(dataset):
            time.sleep(sleep_sec)

    latencies = sorted(r["total_ms"] for r in records)
    p50 = statistics.median(latencies) if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0

    total_cost = sum(r["estimated_cost_usd"] for r in records)
    cost_per_100 = (total_cost / len(records)) * 100.0 if records else 0.0
    faith_pct = (
        sum(1 for r in records if r["judgment"]["faithful"]) / len(records) * 100.0
        if records
        else 0.0
    )
    mean_faith_score = (
        sum(r["judgment"]["faithfulness_score"] for r in records) / len(records) * 100.0
        if records
        else 0.0
    )
    cit_valid_mean = (
        sum(r["citation_validity_pct"] for r in records) / len(records)
        if records
        else 0.0
    )

    summary = {
        "mode": mode,
        "num_queries": len(records),
        "faithfulness_pct": round(faith_pct, 2),
        "mean_claim_faithfulness_pct": round(mean_faith_score, 2),
        "mean_citation_validity_pct": round(cit_valid_mean, 2),
        "median_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in records),
        "total_completion_tokens": sum(r["completion_tokens"] for r in records),
        "cost_per_100_queries_usd": round(cost_per_100, 4),
        "records": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e2e_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_out = export_human_grading_csv(records, out_path=human_csv_path, sample_size=20)
    print(f"\nSaved E2E metrics to {out_dir / 'e2e_eval.json'}")
    print(f"Exported 20-row blank human grading sheet to {csv_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end RAG evaluation and LLM faithfulness judge.")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of queries (0 = all).")
    parser.add_argument("--sleep", type=float, default=1.5, help="Pause between queries for free-tier rate limits.")
    args = parser.parse_args()
    run_e2e_eval(mode=args.mode, limit=args.limit, sleep_sec=args.sleep)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
