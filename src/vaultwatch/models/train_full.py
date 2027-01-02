"""VW-25: Train all models using the frozen full-dataset features."""

import argparse
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baseline import LogRegModel
from .xgb import XGBModel
from .iforest import IsolationForestModel
from .autoencoder import AutoencoderModel


PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/processed/retrain")

FEATURE_COLUMNS = [
    "amount",
    "log_amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "orig_balance_change",
    "dest_balance_change",
    "balance_drained",
    "orig_balance_depletion_ratio",
    "amount_to_balance_ratio",
    "orig_balance_zero",
    "dest_balance_available",
    "hour_of_day",
    "hour_sin",
    "hour_cos",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
    "sender_avg_amount",
    "amount_vs_sender_avg",
    "sender_txns_last_24h",
    "sender_has_history",
    "dest_is_new",
    "receiver_avg_amount",
    "receiver_txns_last_24h",
    "receiver_has_history",
]

MODEL_NAMES = (
    "baseline",
    "xgb",
    "iforest",
    "autoencoder",
)

MODEL_FILENAMES = {
    "baseline": "baseline.joblib",
    "xgb": "xgb.joblib",
    "iforest": "iforest.joblib",
    "autoencoder": "autoencoder.pt",
}


def load_split(split, processed_dir=PROCESSED_DIR):
    """Load frozen features and align binary labels by transaction ID."""

    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    processed_dir = Path(processed_dir)

    features = pd.read_parquet(
        processed_dir / f"features_{split}.parquet"
    )

    expected = ["txn_id"] + FEATURE_COLUMNS

    if features.columns.tolist() != expected:
        raise ValueError(
            f"{split}: feature schema does not match VW-24."
        )

    ids = features["txn_id"]

    if ids.isna().any() or not ids.is_unique:
        raise ValueError(
            f"{split}: invalid or duplicate feature IDs."
        )

    labels = pd.read_parquet(
        processed_dir / f"{split}.parquet",
        columns=["txn_id", "isFraud"],
    )

    if labels["txn_id"].isna().any():
        raise ValueError(f"{split}: missing label IDs.")

    if not labels["txn_id"].is_unique:
        raise ValueError(f"{split}: duplicate label IDs.")

    if len(labels) != len(features):
        raise ValueError(f"{split}: row count mismatch.")

    aligned = labels.set_index("txn_id")["isFraud"].reindex(ids)

    if aligned.isna().any():
        raise ValueError(f"{split}: unmatched transaction IDs.")

    y = aligned.to_numpy()

    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{split}: labels must be binary.")

    X = features.drop(columns="txn_id")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError(f"{split}: non-finite feature values.")

    return ids.to_numpy(), X, y


def create_model(name):
    """Instantiate an existing VaultWatch model."""

    if name == "baseline":
        return LogRegModel(engineered_features=True)

    if name == "xgb":
        return XGBModel()

    if name == "iforest":
        return IsolationForestModel()

    if name == "autoencoder":
        return AutoencoderModel()

    raise ValueError(f"Unknown model: {name}")


def validate_scores(scores, expected_rows):
    """Enforce the prediction contract."""

    scores = np.asarray(scores, dtype=float)

    if scores.shape != (expected_rows,):
        raise ValueError("Incorrect prediction shape.")

    if not np.isfinite(scores).all():
        raise ValueError("Predictions contain non-finite values.")

    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Predictions must be between 0 and 1.")

    return scores


def train_model(
    name,
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Train one model and verify its saved checkpoint."""

    start = time.perf_counter()

    output_dir = Path(output_dir)
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nTraining {name.upper()}...", flush=True)

    _, X_train, y_train = load_split(
        "train", processed_dir
    )

    print(
        f"Training rows: {len(X_train):,}; "
        f"fraud rows: {int(y_train.sum()):,}",
        flush=True,
    )

    model = create_model(name)
    model.fit(X_train, y_train)

    example = X_train.head(5).copy()

    original_scores = validate_scores(
        model.predict_score(example),
        len(example),
    )

    model_path = models_dir / MODEL_FILENAMES[name]
    model.save(model_path)

    del model, X_train, y_train
    gc.collect()

    reloaded = type(create_model(name)).load(model_path)

    reloaded_scores = validate_scores(
        reloaded.predict_score(example),
        len(example),
    )

    np.testing.assert_allclose(
        original_scores,
        reloaded_scores,
        rtol=1e-6,
        atol=1e-8,
    )

    print(f"Saved and verified {model_path}", flush=True)

    elapsed = time.perf_counter() - start
    print(f"Training time: {elapsed:.2f}s", flush=True)

    return reloaded


def score_model(
    name,
    model,
    split,
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Generate predictions without fitting on evaluation data."""

    if split not in ("val", "test"):
        raise ValueError("Only val and test may be scored here.")

    ids, X, _ = load_split(split, processed_dir)

    scores = validate_scores(
        model.predict_score(X),
        len(X),
    )

    predictions = pd.DataFrame({
        "txn_id": ids,
        "score": scores,
    })

    predictions_dir = Path(output_dir) / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    path = predictions_dir / f"{name}_{split}.csv"
    predictions.to_csv(path, index=False)

    print(
        f"Saved {len(predictions):,} predictions to {path}",
        flush=True,
    )

    del X, predictions, scores
    gc.collect()

    return path


def train_all(
    processed_dir=PROCESSED_DIR,
    output_dir=OUTPUT_DIR,
):
    """Train sequentially and generate validation predictions."""

    for name in MODEL_NAMES:
        model = train_model(
            name,
            processed_dir,
            output_dir,
        )

        score_model(
            name,
            model,
            "val",
            processed_dir,
            output_dir,
        )

        del model
        gc.collect()

    print("\nAll four models trained successfully.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--model",
        choices=(*MODEL_NAMES, "all"),
        default="all",
    )

    args = parser.parse_args()

    if args.model == "all":
        train_all()
    else:
        model = train_model(args.model)
        score_model(args.model, model, "val")


if __name__ == "__main__":
    main()
