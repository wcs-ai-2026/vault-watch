"""Choose ensemble weights and an alert threshold on validation data.

Run from the repo root:
    PYTHONPATH=src python -m vaultwatch.ensemble.tune
    PYTHONPATH=src python -m vaultwatch.ensemble.tune --data full
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Avoids a libomp thread-pool crash when XGBoost loads on this Mac; must run before numpy/xgboost import.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import train
from .combine import MODEL_NAMES, CONFIG_PATH
from ..features.features import make_features

MIN_PRECISION = 0.80
WEIGHT_STEP = 0.05
MIN_WEIGHT = 0.05

REPORT_PATH = Path("docs/ensemble_report.md")

# Seed-only extra tuning blocks: each is trained on steps up to `train_max_step`
# and scored on steps (score_min_step, score_max_step]. Seed validation alone
# has only 11 frauds, too few to choose weights from.
SEED_EXTRA_BLOCKS = [
    {"train_max_step": 108, "score_min_step": 108, "score_max_step": 216},
    {"train_max_step": 216, "score_min_step": 216, "score_max_step": 323},
]


def score_all(models, transactions, features):
    """Score one block of rows with all three models."""
    return {
        "xgb": np.asarray(models["xgb"].predict_score(transactions), dtype=float),
        "iforest": np.asarray(models["iforest"].predict_score(features), dtype=float),
        "autoencoder": np.asarray(models["autoencoder"].predict_score(features), dtype=float),
    }


def _seed_block_scores(train_max_step, score_min_step, score_max_step):
    """Train fresh models on an early seed cutoff and score the following block."""
    transactions = pd.read_parquet(train.SEED_PATH)

    train_rows = transactions.loc[transactions["step"] <= train_max_step]
    train_features = make_features(train_rows).drop(columns="txn_id")
    train_labels = train_rows["isFraud"]
    models = train.fit_models(train_rows, train_features, train_labels)

    score_rows = transactions.loc[
        (transactions["step"] > score_min_step) & (transactions["step"] <= score_max_step)
    ]
    score_features = make_features(score_rows).drop(columns="txn_id")
    scores = score_all(models, score_rows, score_features)
    labels = score_rows["isFraud"].to_numpy()
    return scores, labels


def collect_scores(data):
    """Collect the scores and labels used to choose weights and a threshold.

    Returns (tuning_scores, tuning_labels, validation_scores, validation_labels).
    `tuning_*` is what weights/threshold are chosen from; `validation_*` is always
    just the official validation split (steps 324-378), used only to report how
    the chosen setting performs there.
    """
    transactions, features, labels = train.load_split(data, "val")
    models = train.load_saved_models(data)
    validation_scores = score_all(models, transactions, features)
    validation_labels = labels.to_numpy()

    if data == "full":
        return validation_scores, validation_labels, validation_scores, validation_labels

    tuning_scores = {name: [validation_scores[name]] for name in MODEL_NAMES}
    tuning_labels = [validation_labels]
    for block in SEED_EXTRA_BLOCKS:
        block_scores, block_labels = _seed_block_scores(**block)
        for name in MODEL_NAMES:
            tuning_scores[name].append(block_scores[name])
        tuning_labels.append(block_labels)

    tuning_scores = {name: np.concatenate(values) for name, values in tuning_scores.items()}
    tuning_labels = np.concatenate(tuning_labels)
    return tuning_scores, tuning_labels, validation_scores, validation_labels


def weight_grid(step=WEIGHT_STEP, minimum=MIN_WEIGHT):
    """Every weight triple (xgb, iforest, autoencoder) that sums to 1 in steps of `step`.

    Each model gets at least `minimum`.
    """
    units = round(1 / step)
    min_units = round(minimum / step)
    grid = []
    for xgb_units in range(min_units, units - 2 * min_units + 1):
        for iforest_units in range(min_units, units - xgb_units - min_units + 1):
            autoencoder_units = units - xgb_units - iforest_units
            grid.append({
                "xgb": round(xgb_units * step, 10),
                "iforest": round(iforest_units * step, 10),
                "autoencoder": round(autoencoder_units * step, 10),
            })
    return grid


def combine_vectorized(scores, weights):
    """Weighted average of model scores for many rows at once (weights sum to 1)."""
    total = sum(weights[name] for name in MODEL_NAMES)
    return sum(scores[name] * weights[name] for name in MODEL_NAMES) / total


def best_threshold(scores, labels, min_precision=MIN_PRECISION):
    """Find the threshold that catches the most fraud at >= `min_precision` precision.

    Returns a dict with threshold, precision, recall, frauds_caught and total_frauds,
    or None if no threshold reaches `min_precision`.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    total_frauds = int(labels.sum())
    if total_frauds == 0:
        return None

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    grouped = (
        pd.DataFrame({"score": sorted_scores, "label": sorted_labels})
        .groupby("score", sort=False)["label"]
        .agg(["sum", "count"])
        .reset_index()
    )
    cum_tp = grouped["sum"].cumsum().to_numpy()
    cum_n = grouped["count"].cumsum().to_numpy()
    precision = cum_tp / cum_n
    recall = cum_tp / total_frauds

    valid = np.flatnonzero(precision >= min_precision)
    if len(valid) == 0:
        return None

    best_index = int(valid.max())
    lowest_flagged = float(grouped["score"].iloc[best_index])
    if best_index + 1 < len(grouped):
        next_lower = float(grouped["score"].iloc[best_index + 1])
    else:
        next_lower = 0.0
    threshold = (lowest_flagged + next_lower) / 2

    return {
        "threshold": threshold,
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "frauds_caught": int(cum_tp[best_index]),
        "total_frauds": total_frauds,
    }


def choose_weights(scores, labels, min_precision=MIN_PRECISION):
    """Try every weight set and return the one that catches the most fraud.

    Ties are broken by average precision. Returns (weights, threshold_result, average_precision)
    or None if no weight set reaches `min_precision`.
    """
    best = None
    for weights in weight_grid():
        combined = combine_vectorized(scores, weights)
        result = best_threshold(combined, labels, min_precision)
        if result is None:
            continue
        ap = average_precision_score(labels, combined)
        key = (result["frauds_caught"], ap)
        if best is None or key > best[0]:
            best = (key, weights, result, ap)

    if best is None:
        return None
    _, weights, result, ap = best
    return weights, result, ap


def score_at_fixed(scores, labels, threshold):
    flagged = scores > threshold
    labels = np.asarray(labels, dtype=int)
    frauds_caught = int((flagged & (labels == 1)).sum())
    total_frauds = int(labels.sum())
    alerts = int(flagged.sum())
    precision = frauds_caught / alerts if alerts else 0.0
    recall = frauds_caught / total_frauds if total_frauds else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "frauds_caught": frauds_caught,
        "total_frauds": total_frauds,
    }


def write_report(data, tuning_scores, tuning_labels, chosen_weights, chosen_result):
    old_weights = {"xgb": 1 / 3, "iforest": 1 / 3, "autoencoder": 1 / 3}
    average_scores = combine_vectorized(tuning_scores, old_weights)

    old_setup = score_at_fixed(average_scores, tuning_labels, 0.75)
    average_best = best_threshold(average_scores, tuning_labels)
    xgb_best = best_threshold(tuning_scores["xgb"], tuning_labels)

    rows = [
        ("Old setup (average, threshold 0.75)", old_setup, 0.75),
        (
            "Average, best threshold",
            average_best,
            average_best["threshold"] if average_best else None,
        ),
        (
            "XGBoost alone, best threshold",
            xgb_best,
            xgb_best["threshold"] if xgb_best else None,
        ),
        (
            f"Chosen weights {chosen_weights}",
            chosen_result,
            chosen_result["threshold"],
        ),
    ]

    lines = [
        "# Ensemble weights and threshold report",
        "",
        f"Data: `{data}`. Rows used for tuning: {len(tuning_labels):,} "
        f"({int(tuning_labels.sum())} fraud).",
        "",
        "| Setup | Threshold | Precision | Recall | Frauds caught |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, result, threshold in rows:
        if result is None:
            lines.append(f"| {label} | - | - | - | no threshold reaches 80% precision |")
            continue
        threshold_text = f"{threshold:.4f}" if threshold is not None else "-"
        lines.append(
            f"| {label} | {threshold_text} | {result['precision']:.4f} | "
            f"{result['recall']:.4f} | {result['frauds_caught']} / {result['total_frauds']} |"
        )

    chosen_combined = combine_vectorized(tuning_scores, chosen_weights)
    chosen_flagged = chosen_combined > chosen_result["threshold"]

    normal = tuning_labels == 0
    anomaly_rule = np.zeros(len(tuning_labels), dtype=bool)
    for name in ("iforest", "autoencoder"):
        normal_scores = tuning_scores[name][normal]
        cutoff = np.percentile(normal_scores, 99.99)
        anomaly_rule |= tuning_scores[name] > cutoff

    extra_flagged = anomaly_rule & ~chosen_flagged
    extra_alerts = int(extra_flagged.sum())
    extra_frauds = int((extra_flagged & (tuning_labels == 1)).sum())

    lines += [
        "",
        "## Open question: \"any one anomaly model is very sure\" rule",
        "",
        "An alert fires if Isolation Forest or the autoencoder scores above the 99.99th "
        "percentile of their own score among normal transactions in the tuning data, on top "
        "of the chosen weights and threshold.",
        "",
        f"- Extra alerts added: {extra_alerts}",
        f"- Extra frauds caught by those alerts: {extra_frauds}",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved {REPORT_PATH}")


def save_config(data, weights, tuning_result, validation_result):
    config = {}
    if CONFIG_PATH.is_file():
        config = json.loads(CONFIG_PATH.read_text())

    config[data] = {
        "weights": weights,
        "threshold": round(tuning_result["threshold"], 4),
        "tuning": {
            "precision": round(tuning_result["precision"], 4),
            "recall": round(tuning_result["recall"], 4),
            "frauds_caught": tuning_result["frauds_caught"],
            "total_frauds": tuning_result["total_frauds"],
        },
        "validation": {
            "precision": round(validation_result["precision"], 4),
            "recall": round(validation_result["recall"], 4),
            "frauds_caught": validation_result["frauds_caught"],
            "total_frauds": validation_result["total_frauds"],
        },
    }

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {CONFIG_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("seed", "full"), default="seed")
    args = parser.parse_args()

    tuning_scores, tuning_labels, validation_scores, validation_labels = collect_scores(args.data)
    print(f"Tuning rows: {len(tuning_labels):,} ({int(tuning_labels.sum())} fraud)")

    chosen = choose_weights(tuning_scores, tuning_labels)
    if chosen is None:
        print("No weight set reaches 80% precision. Reporting the real number: none found.")
        return
    weights, tuning_result, average_precision = chosen
    print(f"Chosen weights: {weights}")
    print(f"Threshold: {tuning_result['threshold']:.4f}")
    print(
        f"Tuning precision/recall: {tuning_result['precision']:.4f} / "
        f"{tuning_result['recall']:.4f} "
        f"({tuning_result['frauds_caught']} of {tuning_result['total_frauds']} frauds caught)"
    )
    print(f"Average precision: {average_precision:.4f}")

    validation_combined = combine_vectorized(validation_scores, weights)
    validation_result = score_at_fixed(validation_combined, validation_labels, tuning_result["threshold"])
    print(
        f"Validation only: {validation_result['precision']:.4f} precision, "
        f"{validation_result['recall']:.4f} recall "
        f"({validation_result['frauds_caught']} of {validation_result['total_frauds']} frauds caught)"
    )

    save_config(args.data, weights, tuning_result, validation_result)
    write_report(args.data, tuning_scores, tuning_labels, weights, tuning_result)


if __name__ == "__main__":
    main()
