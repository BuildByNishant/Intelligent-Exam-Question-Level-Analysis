"""Retrieval evaluation harness & CI regression gate across dense, BM25, hybrid, and rerank."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional

from src.config import EVAL_DATASET_PATH, EVAL_RESULTS_DIR, THRESHOLDS_PATH
from src.retriever import PedagogyRetriever, RetrievalMode


@dataclass
class QueryEvalDetail:
    id: str
    category: str
    question: str
    expected_chunk_ids: List[str]
    retrieved_chunk_ids: List[str]
    hit: bool
    reciprocal_rank: float
    recall: float
    latency_ms: float


def load_eval_dataset(dataset_path: Path = EVAL_DATASET_PATH) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(dataset_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_retrieval_mode(
    retriever: PedagogyRetriever,
    dataset: List[Dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Run retrieval over all answerable queries and compute Hit-Rate@k, MRR, Recall, and latency."""
    retriever.warmup(include_reranker=(mode == "hybrid_rerank"))

    answerable = [r for r in dataset if r.get("expected_chunk_ids")]
    details: List[QueryEvalDetail] = []

    for row in answerable:
        resp = retriever.retrieve(row["question"], mode=mode, top_k=top_k)
        retrieved_ids = [c.chunk_id for c in resp.chunks]
        expected = set(row["expected_chunk_ids"])

        hit = any(cid in expected for cid in retrieved_ids)
        rr = 0.0
        for idx, cid in enumerate(retrieved_ids, start=1):
            if cid in expected:
                rr = 1.0 / idx
                break
        recall = len(expected.intersection(retrieved_ids)) / len(expected)

        details.append(
            QueryEvalDetail(
                id=row["id"],
                category=row.get("category", ""),
                question=row["question"],
                expected_chunk_ids=row["expected_chunk_ids"],
                retrieved_chunk_ids=retrieved_ids,
                hit=hit,
                reciprocal_rank=round(rr, 6),
                recall=round(recall, 6),
                latency_ms=resp.total_ms,
            )
        )

    latencies = sorted(d.latency_ms for d in details)
    p50 = statistics.median(latencies) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies))) if latencies else 0
    p95 = latencies[p95_idx] if latencies else 0.0

    hit_rate = sum(1 for d in details if d.hit) / len(details) if details else 0.0
    mrr = sum(d.reciprocal_rank for d in details) / len(details) if details else 0.0
    mean_recall = sum(d.recall for d in details) / len(details) if details else 0.0

    return {
        "label": label or f"{mode}_k{top_k}",
        "mode": mode,
        "top_k": top_k,
        "num_total_dataset_queries": len(dataset),
        "num_answerable_queries": len(details),
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "mean_recall_at_k": round(mean_recall, 4),
        "median_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "per_query": [asdict(d) for d in details],
    }


def print_comparison_table(results: List[Dict[str, Any]]) -> None:
    print("\n| Strategy | Top-K | Hit-Rate | MRR | Recall | Median Latency (ms) | p95 Latency (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for res in results:
        print(
            f"| {res['label']} | {res['top_k']} | "
            f"{res['hit_rate_at_k']*100:.1f}% | {res['mrr']:.4f} | "
            f"{res['mean_recall_at_k']*100:.1f}% | {res['median_latency_ms']:.2f} | "
            f"{res['p95_latency_ms']:.2f} |"
        )


def check_ci_gate(result: Dict[str, Any], thresholds_path: Path) -> bool:
    thresholds = json.loads(Path(thresholds_path).read_text(encoding="utf-8"))
    min_hr = float(thresholds["min_hit_rate_at_5"])
    min_mrr = float(thresholds["min_mrr"])
    hr = float(result["hit_rate_at_k"])
    mrr = float(result["mrr"])
    passed = hr >= min_hr and mrr >= min_mrr
    status = "PASS" if passed else "FAIL"
    print(
        f"\n[CI GATE: {status}] hit_rate@5={hr:.4f} (min {min_hr:.4f}), "
        f"mrr={mrr:.4f} (min {min_mrr:.4f})"
    )
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval modes.")
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--all-modes", action="store_true", help="Benchmark baseline + all upgrades.")
    parser.add_argument("--ci-gate", action="store_true", help="Exit 1 if metrics fall below thresholds.")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--dataset", type=Path, default=EVAL_DATASET_PATH)
    parser.add_argument("--out-dir", type=Path, default=EVAL_RESULTS_DIR)
    args = parser.parse_args()

    dataset = load_eval_dataset(args.dataset)
    retriever = PedagogyRetriever()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.all_modes:
        configs = [
            ("dense", 4, "baseline_dense_k4"),
            ("dense", 5, "baseline_dense_k5"),
            ("bm25", 5, "bm25_k5"),
            ("hybrid", 5, "hybrid_rrf_k5"),
            ("hybrid_rerank", 5, "hybrid_rerank_k5"),
        ]
        all_results = []
        for mode, k, label in configs:
            res = evaluate_retrieval_mode(retriever, dataset, mode=mode, top_k=k, label=label)  # type: ignore[arg-type]
            (args.out_dir / f"retrieval_{label}.json").write_text(
                json.dumps(res, indent=2), encoding="utf-8"
            )
            all_results.append(res)

        summary = [
            {k: v for k, v in r.items() if k != "per_query"}
            for r in all_results
        ]
        (args.out_dir / "retrieval_comparison.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print_comparison_table(all_results)
        return

    res = evaluate_retrieval_mode(retriever, dataset, mode=args.mode, top_k=args.top_k)  # type: ignore[arg-type]
    out_file = args.out_dir / f"retrieval_{res['label']}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print_comparison_table([res])

    if args.ci_gate:
        if not check_ci_gate(res, args.thresholds):
            sys.exit(1)


if __name__ == "__main__":
    main()
