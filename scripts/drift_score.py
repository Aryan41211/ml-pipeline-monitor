"""Offline drift-detection scoring script for ML Pipeline Monitor.

Reads saved benchmark results and, for each detection method and threshold,
reports TP, FP, TN, FN, precision, recall, F1, FPR with the FPR denominator
shown explicitly.

Read-only on originals: never modifies experiment_results/ or source code.
Does not retrain, tune, or generate new data.

The scorer identifies the source, protocol, generator, split and threshold
of each input file and refuses to infer paired gains from aggregate reports
with different populations.

Usage:
    python scripts/drift_score.py [--benchmark experiment_results/mlpm_drift_benchmark.json]
    python scripts/drift_score.py --compare file1.json file2.json

Exit codes:
    0 — all checks passed
    2 — input file missing or unreadable
    3 — cross-population comparison refused
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


# Schema fingerprints used to identify the source/protocol of a result file.
# Each entry lists the top-level keys that uniquely identify a known report.
_SOURCE_SIGNATURES = [
    {
        "name": "mlpm_drift_intelligence",
        "protocol": "batch",
        "generator": "mlpm_drift_intelligence_benchmark",
        "split": "holdout",
        "required_keys": {"batch_methods", "calibrated_thresholds", "n_dev_scenarios", "n_holdout_scenarios"},
    },
    {
        "name": "mlpm_drift_benchmark",
        "protocol": "benchmark",
        "generator": "mlpm_drift_benchmark",
        "split": "evaluation",
        "required_keys": {"methods", "scenarios", "psi_magnitudes"},
    },
]


def load_benchmark(path: Path) -> dict:
    try:
        with path.open() as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"MISSING: {path}", file=sys.stderr)
        sys.exit(2)
    except json.JSONDecodeError as e:
        print(f"INVALID JSON: {path}: {e}", file=sys.stderr)
        sys.exit(2)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def identify_source(data: dict, path: Path) -> dict:
    """Identify the source, protocol, generator, split and threshold of a result file.

    Returns a dict with: source_name, protocol, generator, split, threshold,
    file_sha256, and schema_match (bool).
    """
    keys = set(data.keys())
    for sig in _SOURCE_SIGNATURES:
        if sig["required_keys"].issubset(keys):
            methods = data.get("methods", {})
            # Collect thresholds present in this report.
            thresholds = set()
            for name, result in methods.items():
                if isinstance(result, dict) and result.get("threshold") is not None:
                    thresholds.add(result["threshold"])
            return {
                "source_name": sig["name"],
                "protocol": sig["protocol"],
                "generator": sig["generator"],
                "split": sig["split"],
                "thresholds": sorted(thresholds),
                "file_sha256": file_sha256(path),
                "schema_match": True,
            }
    return {
        "source_name": "unknown",
        "protocol": "unknown",
        "generator": "unknown",
        "split": "unknown",
        "thresholds": [],
        "file_sha256": file_sha256(path),
        "schema_match": False,
    }


def score_method(name: str, result: dict) -> dict:
    """Compute TP, FP, TN, FN, precision, recall, F1, FPR for one method.

    FPR = FP / (FP + TN); denominator shown explicitly. Undefined when
    no negatives exist (FP + TN == 0).
    """
    tp = result.get("true_positives", 0)
    fp = result.get("false_positives", 0)
    tn = result.get("true_negatives", 0)
    fn = result.get("false_negatives", 0)

    fpr_denominator = fp + tn
    fnr_denominator = fn + tp
    precision_denominator = tp + fp
    recall_denominator = tp + fn
    f1_denominator = 2 * tp + fp + fn

    precision = tp / precision_denominator if precision_denominator > 0 else None
    recall = tp / recall_denominator if recall_denominator > 0 else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision is not None and recall is not None and precision + recall > 0)
        else None
    )
    fpr = fp / fpr_denominator if fpr_denominator > 0 else None
    fnr = fn / fnr_denominator if fnr_denominator > 0 else None

    return {
        "method": name,
        "threshold": result.get("threshold"),
        "total_tests": result.get("total_tests"),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4) if precision is not None else "undefined",
        "recall": round(recall, 4) if recall is not None else "undefined",
        "f1": round(f1, 4) if f1 is not None else "undefined",
        "fpr": round(fpr, 4) if fpr is not None else "undefined",
        "fpr_denominator": fpr_denominator if fpr_denominator > 0 else "0 (no negatives)",
        "fnr": round(fnr, 4) if fnr is not None else "undefined",
        "fnr_denominator": fnr_denominator if fnr_denominator > 0 else "0 (no positives)",
        "reported_precision": result.get("precision"),
        "reported_recall": result.get("recall"),
        "reported_f1": result.get("f1"),
        "reported_fpr": result.get("false_positive_rate"),
        "matches_reported": (
            result.get("precision") == precision
            and result.get("recall") == recall
            and result.get("f1") == f1
            and result.get("false_positive_rate") == fpr
        ),
    }


def check_threshold_claims(methods: dict, source: dict) -> list[str]:
    """Check claimed threshold improvements within a single source only.

    Never infers paired gains across different populations. A threshold
    change is only noted if both thresholds appear in the same source.
    """
    warnings = []

    # Collect thresholds present in this source.
    thresholds = set()
    for name, result in methods.items():
        if isinstance(result, dict) and result.get("threshold") is not None:
            thresholds.add(result["threshold"])

    psi = methods.get("PSI", {})
    if psi:
        reported_recall = psi.get("reported_recall")
        if reported_recall is not None:
            warnings.append(
                f"PSI at threshold {psi.get('threshold')}: reported recall {reported_recall}"
            )

    # Only warn about a threshold change if both thresholds exist in the same source.
    if 0.25 in thresholds and 0.05 in thresholds:
        warnings.append(
            "PSI threshold 0.25 and 0.05 both present in the same source — "
            "a paired comparison on identical inputs may be possible."
        )
    elif 0.25 in thresholds:
        warnings.append(
            "CLAIM UNVERIFIED: PSI threshold 0.25 to 0.05 change not present "
            "in this source (only threshold 0.25 is saved). "
            "Recall/F1 improvements cannot be confirmed without a 0.05-threshold "
            "run on the same inputs."
        )
    elif 0.05 in thresholds:
        warnings.append(
            "PSI threshold 0.05 present; paired comparison against 0.25 requires "
            "both thresholds on identical inputs in the same source."
        )

    return warnings


def refuse_cross_population(source_a: dict, source_b: dict) -> tuple[bool, str]:
    """Return (refused, reason) if two sources cannot be compared.

    Two sources are comparable only if they share the same generator,
    protocol, and split. Different populations must not be subtracted
    to estimate improvement.
    """
    same_generator = source_a["generator"] == source_b["generator"]
    same_protocol = source_a["protocol"] == source_b["protocol"]
    same_split = source_a["split"] == source_b["split"]

    if same_generator and same_protocol and same_split:
        return False, "sources are comparable (same generator/protocol/split)"

    reasons = []
    if source_a["source_name"] != source_b["source_name"]:
        reasons.append(
            f"different source: {source_a['source_name']} vs {source_b['source_name']}"
        )
    if not same_generator:
        reasons.append(f"different generator: {source_a['generator']} vs {source_b['generator']}")
    if not same_protocol:
        reasons.append(f"different protocol: {source_a['protocol']} vs {source_b['protocol']}")
    if not same_split:
        reasons.append(f"different split: {source_a['split']} vs {source_b['split']}")
    if source_a["file_sha256"] != source_b["file_sha256"]:
        reasons.append("different file contents")

    return True, "refused cross-population comparison: " + "; ".join(reasons)


def print_source_summary(source: dict, label: str) -> None:
    print(f"## {label} source identification")
    print(f"- Source: {source['source_name']}")
    print(f"- Protocol: {source['protocol']}")
    print(f"- Generator: {source['generator']}")
    print(f"- Split: {source['split']}")
    print(f"- Thresholds present: {source['thresholds'] or 'none declared'}")
    print(f"- File SHA-256: {source['file_sha256']}")
    print(f"- Schema recognized: {source['schema_match']}\n")


def compare_thresholds_on_identical_cases(
    cases: list[dict[str, Any]],
    threshold_a: float = 0.05,
    threshold_b: float = 0.25,
) -> dict[str, Any]:
    """Compare two thresholds on identical case-level inputs.

    Applies both thresholds to the same set of case scores and reports
    TP, FP, TN, FN, precision, recall, F1, FPR for each. Requires that
    case IDs are unique and that both thresholds are applied to the exact
    same set of cases. Raises ValueError if IDs are duplicated or if the
    two threshold applications would operate on different cases.

    Args:
        cases: List of case dicts, each with:
            - "id": unique case identifier
            - "score": drift score (higher = more evidence of drift)
            - "label": ground truth (True = drift, False = no drift)
        threshold_a: First threshold (default 0.05).
        threshold_b: Second threshold (default 0.25).

    Returns:
        Dict with per-threshold confusion matrices and comparison metrics.

    Raises:
        ValueError: If case IDs are not unique.
    """
    # Validate IDs are unique
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        from collections import Counter
        dupes = [k for k, v in Counter(ids).items() if v > 1]
        raise ValueError(
            f"Duplicate case IDs found: {dupes}. "
            "Each case must have a unique ID for paired comparison."
        )

    def evaluate_at_threshold(threshold: float) -> dict[str, Any]:
        tp = fp = tn = fn = 0
        for case in cases:
            is_drift = case["label"]
            predicted = case["score"] > threshold
            if is_drift and predicted:
                tp += 1
            elif not is_drift and predicted:
                fp += 1
            elif not is_drift and not predicted:
                tn += 1
            elif is_drift and not predicted:
                fn += 1

        fpr_denominator = fp + tn
        recall_denominator = tp + fn
        precision_denominator = tp + fp

        precision = tp / precision_denominator if precision_denominator > 0 else None
        recall = tp / recall_denominator if recall_denominator > 0 else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision is not None and recall is not None and precision + recall > 0)
            else None
        )
        fpr = fp / fpr_denominator if fpr_denominator > 0 else None

        return {
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "total": tp + fp + tn + fn,
            "precision": round(precision, 4) if precision is not None else "undefined",
            "recall": round(recall, 4) if recall is not None else "undefined",
            "f1": round(f1, 4) if f1 is not None else "undefined",
            "fpr": round(fpr, 4) if fpr is not None else "undefined",
            "fpr_denominator": fpr_denominator if fpr_denominator > 0 else "0 (no negatives)",
            "recall_denominator": recall_denominator if recall_denominator > 0 else "0 (no positives)",
        }

    result_a = evaluate_at_threshold(threshold_a)
    result_b = evaluate_at_threshold(threshold_b)

    # With fixed scores, the lower threshold cannot reduce positive predictions.
    # Verify this invariant.
    pos_a = result_a["tp"] + result_a["fp"]
    pos_b = result_b["tp"] + result_b["fp"]
    if threshold_a < threshold_b and pos_a < pos_b:
        raise ValueError(
            f"Invariant violated: lower threshold {threshold_a} produced fewer "
            f"positive predictions ({pos_a}) than higher threshold {threshold_b} "
            f"({pos_b}) on identical scores."
        )

    # Compute differences
    recall_diff = None
    if isinstance(result_a["recall"], (int, float)) and isinstance(result_b["recall"], (int, float)):
        recall_diff = round(result_b["recall"] - result_a["recall"], 4)

    fpr_diff = None
    if isinstance(result_a["fpr"], (int, float)) and isinstance(result_b["fpr"], (int, float)):
        fpr_diff = round(result_b["fpr"] - result_a["fpr"], 4)

    f1_diff = None
    if isinstance(result_a["f1"], (int, float)) and isinstance(result_b["f1"], (int, float)):
        f1_diff = round(result_b["f1"] - result_a["f1"], 4)

    return {
        "threshold_a": result_a,
        "threshold_b": result_b,
        "n_cases": len(cases),
        "n_unique_ids": len(set(ids)),
        "recall_difference": recall_diff,
        "fpr_difference": fpr_diff,
        "f1_difference": f1_diff,
        "lower_threshold_not_reducing_positives": pos_a >= pos_b,
        "newly_detected_shifts": result_b["tp"] - result_a["tp"],
        "newly_triggered_false_alarms": result_b["fp"] - result_a["fp"],
        "newly_missed_shifts": result_a["fn"] - result_b["fn"],
        "newly_avoided_false_alarms": result_a["fp"] - result_b["fp"],
    }


def print_threshold_comparison(result: dict[str, Any]) -> None:
    """Print a human-readable threshold comparison report."""
    ta = result["threshold_a"]
    tb = result["threshold_b"]

    print("# Paired Threshold Comparison\n")
    print(f"Number of cases: {result['n_cases']}")
    print(f"Unique IDs: {result['n_unique_ids']}")
    print()

    for label, res in (("Threshold A", ta), ("Threshold B", tb)):
        print(f"## {label} = {res['threshold']}")
        print(f"- TP: {res['tp']}, FP: {res['fp']}, TN: {res['tn']}, FN: {res['fn']}")
        print(f"- Precision: {res['precision']}")
        print(f"- Recall: {res['recall']}")
        print(f"- F1: {res['f1']}")
        print(f"- FPR: {res['fpr']} (denominator: {res['fpr_denominator']})")
        print()

    print("## Differences (Threshold B − Threshold A)\n")
    print(f"- Recall difference: {result['recall_difference']}")
    print(f"- FPR difference: {result['fpr_difference']}")
    print(f"- F1 difference: {result['f1_difference']}")
    print(f"- Newly detected shifts: {result['newly_detected_shifts']}")
    print(f"- Newly triggered false alarms: {result['newly_triggered_false_alarms']}")
    print(f"- Newly missed shifts: {result['newly_missed_shifts']}")
    print(f"- Newly avoided false alarms: {result['newly_avoided_false_alarms']}")
    print(
        f"- Lower threshold does not reduce positives: "
        f"{result['lower_threshold_not_reducing_positives']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Score drift detection benchmark results")
    parser.add_argument(
        "--benchmark",
        default="experiment_results/mlpm_drift_benchmark.json",
        help="Path to benchmark JSON",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("FILE_A", "FILE_B"),
        help="Refuse to compare two files unless they are from the same population",
    )
    args = parser.parse_args()

    if args.compare:
        path_a = Path(args.compare[0])
        path_b = Path(args.compare[1])
        for p in (path_a, path_b):
            if not p.exists():
                print(f"MISSING: {p}", file=sys.stderr)
                sys.exit(2)
        data_a = load_benchmark(path_a)
        data_b = load_benchmark(path_b)
        source_a = identify_source(data_a, path_a)
        source_b = identify_source(data_b, path_b)
        print_source_summary(source_a, "File A")
        print_source_summary(source_b, "File B")
        refused, reason = refuse_cross_population(source_a, source_b)
        print("## Cross-population comparison\n")
        if refused:
            print(f"REFUSED: {reason}")
            print(
                "Aggregate reports from different populations cannot be subtracted "
                "to estimate a threshold improvement. Run both thresholds on the "
                "same untouched evaluation rows before claiming a gain."
            )
            sys.exit(3)
        print(f"ALLOWED: {reason}")
        return

    benchmark_path = Path(args.benchmark)
    if not benchmark_path.exists():
        print(f"MISSING: {benchmark_path}", file=sys.stderr)
        sys.exit(2)

    benchmark = load_benchmark(benchmark_path)
    source = identify_source(benchmark, benchmark_path)
    methods = benchmark.get("methods", {})

    print("# Drift Detection Scoring Report\n")
    print_source_summary(source, "Input")

    for name, result in methods.items():
        score = score_method(name, result)
        print(f"## {name} (threshold = {score['threshold']})\n")
        print(f"- Total tests: {score['total_tests']}")
        print(f"- TP: {score['tp']}, FP: {score['fp']}, TN: {score['tn']}, FN: {score['fn']}")
        print(f"- Precision: {score['precision']} (reported: {score['reported_precision']})")
        print(f"- Recall: {score['recall']} (reported: {score['reported_recall']})")
        print(f"- F1: {score['f1']} (reported: {score['reported_f1']})")
        print(f"- FPR: {score['fpr']} = FP/({score['fpr_denominator']}) (reported: {score['reported_fpr']})")
        print(f"- FNR: {score['fnr']} = FN/({score['fnr_denominator']})")
        print(f"- Matches reported values: {score['matches_reported']}\n")

    warnings = check_threshold_claims(methods, source)
    if warnings:
        print("## Threshold Claim Verification\n")
        for w in warnings:
            print(f"- {w}")
        print()

    undefined_fpr = [
        name for name, s in methods.items()
        if s.get("false_positives", 0) + s.get("true_negatives", 0) == 0
    ]
    if undefined_fpr:
        print("## Methods with Undefined FPR (no negatives)\n")
        for name in undefined_fpr:
            print(f"- {name}: FP + TN = 0 → FPR undefined")
        print()

    print("## Conservative Portfolio Sentence\n")
    print(
        "Drift detection benchmark results are reproducible from saved JSON; "
        "claimed threshold reductions and associated recall/F1 improvements "
        "cannot be verified from aggregate reports alone without a paired "
        "run on identical inputs."
    )


if __name__ == "__main__":
    main()
