"""VW-25: Validation tuning and locked-test evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ..models.train_full import (
    MODEL_NAMES,
    MODEL_FILENAMES,
    PROCESSED_DIR,
    OUTPUT_DIR,
    create_model,
    score_model,
    validate_scores,
)

from ..ensemble.tune import (
    choose_weights,
    best_threshold,
    combine_vectorized,
)


MIN_PRECISION = 0.80
MIN_RECALL = 0.85


def load_predictions(
    split,
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Align every model's predictions with the true labels."""

    if split not in ("val", "test"):
        raise ValueError("Expected val or test split.")

    labels = pd.read_parquet(
        Path(processed_dir) / f"{split}.parquet",
        columns=["txn_id", "isFraud"],
    )

    if labels["txn_id"].isna().any():
        raise ValueError("Missing transaction IDs.")

    if not labels["txn_id"].is_unique:
        raise ValueError("Duplicate label IDs.")

    y = labels["isFraud"].to_numpy()

    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")

    ids = labels["txn_id"]
    scores = {}

    for name in MODEL_NAMES:
        path = (
            Path(output_dir)
            / "predictions"
            / f"{name}_{split}.csv"
        )

        predictions = pd.read_csv(path)

        if predictions.columns.tolist() != ["txn_id", "score"]:
            raise ValueError(f"{name}: invalid prediction schema.")

        if predictions["txn_id"].isna().any():
            raise ValueError(f"{name}: missing IDs.")

        if not predictions["txn_id"].is_unique:
            raise ValueError(f"{name}: duplicate IDs.")

        if len(predictions) != len(labels):
            raise ValueError(f"{name}: row count mismatch.")

        aligned = (
            predictions.set_index("txn_id")["score"]
            .reindex(ids)
            .to_numpy()
        )

        scores[name] = validate_scores(
            aligned, len(labels)
        )

    return ids.to_numpy(), y, scores


def calculate_metrics(y, scores, threshold):
    """Evaluate a fixed threshold without changing it."""

    y = np.asarray(y)
    scores = validate_scores(scores, len(y))

    flagged = scores > threshold

    precision = precision_score(
        y, flagged, zero_division=0
    )

    recall = recall_score(
        y, flagged, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y, flagged, labels=[0, 1]
    ).ravel()

    return {
        "rows": int(len(y)),
        "frauds": int(y.sum()),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(
            f1_score(y, flagged, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y, scores)
        ),
        "roc_auc": (
            float(roc_auc_score(y, scores))
            if len(np.unique(y)) == 2
            else None
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "precision_target_met": bool(
            precision >= MIN_PRECISION
        ),
        "recall_target_met": bool(
            recall >= MIN_RECALL
        ),
        "both_targets_met": bool(
            precision >= MIN_PRECISION
            and recall >= MIN_RECALL
        ),
    }


def select_threshold(scores, y):
    """Reuse VW-48's validation threshold search."""

    result = best_threshold(
        scores, y, min_precision=MIN_PRECISION
    )

    if result is None:
        return {
            "threshold": 0.5,
            "selection": "fallback_0.5",
            "precision_constraint_met": False,
        }

    # Verify the actual strict > threshold decision.
    threshold = float(result["threshold"])
    metrics = calculate_metrics(y, scores, threshold)

    if not metrics["precision_target_met"]:
        return {
            "threshold": 0.5,
            "selection": "fallback_0.5",
            "precision_constraint_met": False,
        }

    return {
        "threshold": threshold,
        "selection": "validation_tuned",
        "precision_constraint_met": True,
    }


def tune_validation(
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Choose all operating thresholds using validation only."""

    _, y, scores = load_predictions(
        "val", processed_dir, output_dir
    )

    config = {
        "tuned_on": "val",
        "precision_target": MIN_PRECISION,
        "recall_target": MIN_RECALL,
        "models": {},
    }

    for name in MODEL_NAMES:
        config["models"][name] = select_threshold(
            scores[name], y
        )

    print("Searching ensemble weights...", flush=True)

    chosen = choose_weights(
        scores, y, min_precision=MIN_PRECISION
    )

    if chosen is None:
        raise RuntimeError(
            "No ensemble weights achieve 80% "
            "validation precision. No test evaluation run."
        )

    weights, result, _ = chosen

    combined = combine_vectorized(scores, weights)
    threshold = float(result["threshold"])

    metrics = calculate_metrics(y, combined, threshold)

    if not metrics["precision_target_met"]:
        raise RuntimeError(
            "Selected ensemble threshold fails the "
            "validation precision constraint."
        )

    config["ensemble"] = {
        "weights": weights,
        "threshold": threshold,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "evaluation_config.json"

    # Preserve full threshold precision.
    path.write_text(
        json.dumps(config, indent=2, allow_nan=False)
        + "\n"
    )

    print(f"Saved frozen evaluation config: {path}")

    return config


def generate_test_predictions(
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Score test data only after validation tuning."""

    output_dir = Path(output_dir)

    if not (output_dir / "evaluation_config.json").is_file():
        raise RuntimeError(
            "Complete validation tuning before test scoring."
        )

    for name in MODEL_NAMES:
        model_class = type(create_model(name))

        model = model_class.load(
            output_dir / "models" / MODEL_FILENAMES[name]
        )

        score_model(
            name,
            model,
            "test",
            processed_dir,
            output_dir,
        )

        del model


def evaluate_split(
    split,
    config,
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Apply the frozen configuration without retuning."""

    if config.get("tuned_on") != "val":
        raise ValueError(
            "Configuration must be tuned on validation."
        )

    ids, y, scores = load_predictions(
        split, processed_dir, output_dir
    )

    results = {}

    for name in MODEL_NAMES:
        threshold = config["models"][name]["threshold"]

        results[name] = calculate_metrics(
            y, scores[name], threshold
        )

    combined = combine_vectorized(
        scores, config["ensemble"]["weights"]
    )

    threshold = config["ensemble"]["threshold"]

    results["ensemble"] = calculate_metrics(
        y, combined, threshold
    )

    predictions = pd.DataFrame({
        "txn_id": ids,
        "score": combined,
    })

    predictions.to_csv(
        Path(output_dir)
        / "predictions"
        / f"ensemble_{split}.csv",
        index=False,
    )

    return results


def run_evaluation(
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    output_dir = Path(output_dir)
    config_path = output_dir / "evaluation_config.json"

    # Prevent accidentally using an old configuration.
    config_path.unlink(missing_ok=True)

    config = tune_validation(
        processed_dir, output_dir
    )

    validation = evaluate_split(
        "val", config, processed_dir, output_dir
    )

    generate_test_predictions(
        processed_dir, output_dir
    )

    test = evaluate_split(
        "test", config, processed_dir, output_dir
    )

    report = {
        "configuration": config,
        "validation": validation,
        "test": test,
    }

    report_path = output_dir / "evaluation_report.json"

    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False)
        + "\n"
    )

    rows = []

    for split, results in [
        ("val", validation),
        ("test", test),
    ]:
        for name, metrics in results.items():
            rows.append({
                "split": split,
                "model": name,
                **metrics,
            })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        output_dir / "evaluation_summary.csv",
        index=False,
    )

    print("\nEvaluation results:")
    print(summary[[
        "split",
        "model",
        "precision",
        "recall",
        "f1",
        "pr_auc",
        "roc_auc",
        "both_targets_met",
    ]].round(4).to_string(index=False))

    print(f"\nSaved report: {report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    args = parser.parse_args()

    run_evaluation(
        args.processed_dir,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
