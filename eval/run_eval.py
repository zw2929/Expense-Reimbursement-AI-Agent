"""
Evaluation harness for the expense extraction agent.

Compares the agent's predictions against a hand-labeled golden set and reports
field-level accuracy, item precision/recall, a category confusion list, and —
most importantly for a review tool — how well the `needs_review` routing
catches the predictions that are actually wrong.

Usage:
    # Run on bundled demo data (no API key needed):
    python eval/run_eval.py --demo

    # Compare your own predictions vs golden:
    python eval/run_eval.py --golden eval/golden.json --predictions preds.json

    # Gate CI on a minimum overall field accuracy:
    python eval/run_eval.py --demo --min-accuracy 0.7

Data format (both golden and predictions): a JSON object mapping each receipt
filename to a list of item objects:

    {
      "receipt_001.pdf": [
        {"date": "10/08/25", "amount": 343.97,
         "broad_category": "Train,flight,boat",
         "type_of_reimbursement": "Train,flight,boat",
         "location": "San Diego, CA", "item_purpose": "Flight SAN-DFW",
         "confidence": 0.95, "needs_review": false}
      ]
    }

Predictions may include `confidence`, `needs_review`, and `risk_flags`;
golden does not need them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
SCORED_FIELDS = ["amount", "date", "broad_category", "type_of_reimbursement"]


def _load(path: Path) -> Dict[str, List[dict]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _amount_close(a: Any, b: Any, abs_tol: float = 0.01) -> bool:
    fa, fb = _to_float(a), _to_float(b)
    if fa is None or fb is None:
        return False
    return abs(fa - fb) <= abs_tol


def _match_distance(pred: dict, gold: dict) -> Optional[float]:
    """Lower is closer. None means too far to be the same item."""
    pa, ga = _to_float(pred.get("amount")), _to_float(gold.get("amount"))
    if pa is None or ga is None:
        return None
    diff = abs(pa - ga)
    tol = max(2.0, 0.15 * abs(ga))  # generous: matching != exactness
    if diff > tol:
        return None
    date_penalty = 0.0 if str(pred.get("date")) == str(gold.get("date")) else 0.5
    return diff + date_penalty


def _match_items(preds: List[dict], golds: List[dict]) -> Tuple[List[Tuple[dict, dict]], List[dict], List[dict]]:
    """Greedy nearest-amount matching within a single receipt.

    Returns (matched_pairs, unmatched_preds [false positives], unmatched_golds [false negatives]).
    """
    remaining_golds = list(enumerate(golds))
    matched: List[Tuple[dict, dict]] = []
    unmatched_preds: List[dict] = []
    used_gold_idx = set()

    for p in preds:
        best = None
        best_dist = None
        for gi, g in remaining_golds:
            if gi in used_gold_idx:
                continue
            d = _match_distance(p, g)
            if d is None:
                continue
            if best_dist is None or d < best_dist:
                best_dist, best = d, (gi, g)
        if best is None:
            unmatched_preds.append(p)
        else:
            used_gold_idx.add(best[0])
            matched.append((p, best[1]))

    unmatched_golds = [g for gi, g in enumerate(golds) if gi not in used_gold_idx]
    return matched, unmatched_preds, unmatched_golds


def _field_correct(field: str, pred: dict, gold: dict) -> bool:
    if field == "amount":
        return _amount_close(pred.get("amount"), gold.get("amount"))
    return str(pred.get(field) or "").strip() == str(gold.get(field) or "").strip()


def evaluate(golden: Dict[str, List[dict]], predictions: Dict[str, List[dict]]) -> Dict[str, Any]:
    field_correct = {f: 0 for f in SCORED_FIELDS}
    field_total = {f: 0 for f in SCORED_FIELDS}
    confusion: List[Dict[str, str]] = []  # category mismatches

    n_matched = n_fp = n_fn = 0
    # Routing effectiveness counters.
    wrong_total = 0          # matched pairs wrong on >=1 field
    wrong_flagged = 0        # ...of which prediction had needs_review=True
    flagged_total = 0        # predictions with needs_review=True (matched)
    flagged_wrong = 0        # ...that were actually wrong

    for fname, golds in golden.items():
        preds = predictions.get(fname, [])
        matched, fps, fns = _match_items(preds, golds)
        n_matched += len(matched)
        n_fp += len(fps)
        n_fn += len(fns)

        for pred, gold in matched:
            is_wrong = False
            for f in SCORED_FIELDS:
                field_total[f] += 1
                if _field_correct(f, pred, gold):
                    field_correct[f] += 1
                else:
                    is_wrong = True
                    if f in ("broad_category", "type_of_reimbursement"):
                        confusion.append(
                            {"file": fname, "field": f,
                             "predicted": str(pred.get(f)), "actual": str(gold.get(f))}
                        )
            flagged = bool(pred.get("needs_review"))
            if flagged:
                flagged_total += 1
                if is_wrong:
                    flagged_wrong += 1
            if is_wrong:
                wrong_total += 1
                if flagged:
                    wrong_flagged += 1

    overall_correct = sum(field_correct.values())
    overall_total = sum(field_total.values())

    def ratio(a: int, b: int) -> float:
        return round(a / b, 4) if b else 0.0

    precision = ratio(n_matched, n_matched + n_fp)
    recall = ratio(n_matched, n_matched + n_fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0

    return {
        "items": {
            "matched": n_matched, "false_positives": n_fp, "false_negatives": n_fn,
            "precision": precision, "recall": recall, "f1": f1,
        },
        "field_accuracy": {f: ratio(field_correct[f], field_total[f]) for f in SCORED_FIELDS},
        "overall_field_accuracy": ratio(overall_correct, overall_total),
        "routing": {
            # Of the predictions that were actually wrong, how many did we flag?
            "wrong_caught_recall": ratio(wrong_flagged, wrong_total),
            # Of the predictions we flagged, how many were actually wrong?
            "review_precision": ratio(flagged_wrong, flagged_total),
            "wrong_total": wrong_total, "wrong_flagged": wrong_flagged,
            "flagged_total": flagged_total,
        },
        "category_confusion": confusion,
    }


def print_report(result: Dict[str, Any]) -> None:
    it = result["items"]
    print("\n================ EXTRACTION EVAL ================")
    print(f"Items   matched={it['matched']}  FP={it['false_positives']}  FN={it['false_negatives']}")
    print(f"        precision={it['precision']}  recall={it['recall']}  f1={it['f1']}")
    print("\nField accuracy (on matched items):")
    for f, acc in result["field_accuracy"].items():
        print(f"  {f:<24} {acc:.1%}")
    print(f"  {'OVERALL':<24} {result['overall_field_accuracy']:.1%}")

    r = result["routing"]
    print("\nReview-routing effectiveness:")
    print(f"  wrong predictions caught (recall): {r['wrong_caught_recall']:.1%}"
          f"  ({r['wrong_flagged']}/{r['wrong_total']})")
    print(f"  review-queue precision:            {r['review_precision']:.1%}"
          f"  ({r['flagged_total']} flagged)")

    if result["category_confusion"]:
        print("\nCategory mismatches:")
        for c in result["category_confusion"]:
            print(f"  [{c['file']}] {c['field']}: predicted '{c['predicted']}' != actual '{c['actual']}'")
    print("================================================\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate expense extraction against a golden set.")
    ap.add_argument("--golden", help="Path to golden JSON.")
    ap.add_argument("--predictions", help="Path to predictions JSON.")
    ap.add_argument("--demo", action="store_true", help="Use bundled demo data (no API key needed).")
    ap.add_argument("--min-accuracy", type=float, default=None,
                    help="Exit non-zero if overall field accuracy is below this (for CI).")
    args = ap.parse_args()

    if args.demo:
        golden_path = HERE / "examples" / "golden.example.json"
        preds_path = HERE / "examples" / "predictions.example.json"
    else:
        if not (args.golden and args.predictions):
            ap.error("provide --golden and --predictions, or use --demo")
        golden_path, preds_path = Path(args.golden), Path(args.predictions)

    result = evaluate(_load(golden_path), _load(preds_path))
    print_report(result)

    if args.min_accuracy is not None and result["overall_field_accuracy"] < args.min_accuracy:
        print(f"FAIL: overall field accuracy {result['overall_field_accuracy']:.1%} "
              f"< threshold {args.min_accuracy:.1%}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
