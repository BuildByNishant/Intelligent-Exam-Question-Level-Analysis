"""Compute human vs. LLM faithfulness judge agreement (Cohen's kappa) and hand-graded correctness."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import EVAL_RESULTS_DIR, HUMAN_GRADING_PATH


def cohens_kappa(y_true: List[int], y_pred: List[int]) -> float:
    """Compute binary Cohen's kappa without division-by-zero on degenerate inputs."""
    n = len(y_true)
    if n == 0:
        return 0.0
    p_o = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    p_yes_true = sum(1 for a in y_true if a == 1) / n
    p_yes_pred = sum(1 for b in y_pred if b == 1) / n
    p_e = (p_yes_true * p_yes_pred) + ((1.0 - p_yes_true) * (1.0 - p_yes_pred))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def confusion_counts(y_human: List[int], y_judge: List[int]) -> Dict[str, int]:
    tp = sum(1 for h, j in zip(y_human, y_judge) if h == 1 and j == 1)
    tn = sum(1 for h, j in zip(y_human, y_judge) if h == 0 and j == 0)
    fp = sum(1 for h, j in zip(y_human, y_judge) if h == 0 and j == 1)
    fn = sum(1 for h, j in zip(y_human, y_judge) if h == 1 and j == 0)
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def compute_agreement_from_rows(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    human_faithful: List[int] = []
    judge_faithful: List[int] = []
    correctness_scores: List[int] = []

    for idx, row in enumerate(rows, start=1):
        hf_raw = str(row.get("human_faithful", "")).strip()
        hc_raw = str(row.get("human_correctness", "")).strip()
        jf_raw = str(row.get("judge_faithful", "")).strip()
        if hf_raw not in {"0", "1"}:
            raise ValueError(
                f"Row {idx} ({row.get('id', '?')}): human_faithful must be 0 or 1, got {hf_raw!r}. "
                "Please complete manual grading first."
            )
        if hc_raw not in {"0", "1", "2"}:
            raise ValueError(
                f"Row {idx} ({row.get('id', '?')}): human_correctness must be 0, 1, or 2, got {hc_raw!r}."
            )
        human_faithful.append(int(hf_raw))
        judge_faithful.append(int(jf_raw))
        correctness_scores.append(int(hc_raw))

    n = len(rows)
    agreement_pct = round(
        sum(1 for h, j in zip(human_faithful, judge_faithful) if h == j) / n * 100.0, 2
    )
    kappa = cohens_kappa(human_faithful, judge_faithful)
    cm = confusion_counts(human_faithful, judge_faithful)
    mean_correctness_pct = round(sum(correctness_scores) / (2.0 * n) * 100.0, 2)

    return {
        "num_graded": n,
        "raw_agreement_pct": agreement_pct,
        "cohens_kappa": kappa,
        "confusion_matrix": cm,
        "human_faithfulness_pct": round(sum(human_faithful) / n * 100.0, 2),
        "judge_faithfulness_pct": round(sum(judge_faithful) / n * 100.0, 2),
        "mean_hand_graded_correctness_pct": mean_correctness_pct,
        "correctness_distribution": {
            "incorrect_0": correctness_scores.count(0),
            "partial_1": correctness_scores.count(1),
            "correct_2": correctness_scores.count(2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute human vs. LLM judge agreement.")
    parser.add_argument("--csv", type=Path, default=HUMAN_GRADING_PATH)
    parser.add_argument("--out", type=Path, default=EVAL_RESULTS_DIR / "judge_calibration.json")
    args = parser.parse_args()

    with Path(args.csv).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    report = compute_agreement_from_rows(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
