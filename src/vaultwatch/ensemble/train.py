"""Train the three real models and save them to models_saved/.

Run from the repo root:
    PYTHONPATH=src python -m vaultwatch.ensemble.train
    PYTHONPATH=src python -m vaultwatch.ensemble.train --data full
"""

import argparse
import os
import sys
from pathlib import Path

# Avoids a libomp thread-pool crash when XGBoost loads on this Mac; must run before numpy/xgboost import.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from ..data.split import TRAIN_END, VAL_END
from ..features.features import make_features
from ..models.autoencoder import AutoencoderModel
from ..models.iforest import IsolationForestModel
from ..models.xgb import XGBModel

SEED_PATH = Path("data/seed/paysim_sample.parquet")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models_saved")

MODEL_FILENAMES = {
    "seed": {"xgb": "xgb_seed.joblib", "iforest": "iforest_seed.joblib", "autoencoder": "autoencoder_seed.pt"},
    "full": {"xgb": "xgb.joblib", "iforest": "iforest.joblib", "autoencoder": "autoencoder.pt"},
}


def load_split(data, split):
    """Load one split's raw transactions and engineered features.

    `split` must be "train" or "val" (the test split is never used here).
    """
    if split not in ("train", "val"):
        raise ValueError("Only the 'train' or 'val' splits may be loaded here.")
    if data not in ("seed", "full"):
        raise ValueError("data must be 'seed' or 'full'.")

    if data == "seed":
        transactions = pd.read_parquet(SEED_PATH)
        if split == "train":
            transactions = transactions.loc[transactions["step"] <= TRAIN_END]
        else:
            transactions = transactions.loc[
                (transactions["step"] > TRAIN_END) & (transactions["step"] <= VAL_END)
            ]
        features = make_features(transactions).drop(columns="txn_id")
    else:
        transactions = pd.read_parquet(PROCESSED_DIR / f"{split}.parquet")
        features = pd.read_parquet(PROCESSED_DIR / f"features_{split}.parquet")
        if not transactions["txn_id"].equals(features["txn_id"]):
            raise ValueError(f"{split} transactions and features have mismatched txn_id columns.")
        features = features.drop(columns="txn_id")

    labels = transactions["isFraud"]
    return transactions, features, labels


def fit_models(transactions, features, labels):
    """Fit the three models on one block of training data."""
    xgb_model = XGBModel()
    xgb_model.fit(transactions, labels)

    iforest_model = IsolationForestModel()
    iforest_model.fit(features, labels)

    autoencoder_model = AutoencoderModel()
    autoencoder_model.fit(features, labels)

    return {"xgb": xgb_model, "iforest": iforest_model, "autoencoder": autoencoder_model}


def save_models(models, data):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    filenames = MODEL_FILENAMES[data]
    models["xgb"].save(MODELS_DIR / filenames["xgb"])
    models["iforest"].save(MODELS_DIR / filenames["iforest"])
    models["autoencoder"].save(MODELS_DIR / filenames["autoencoder"])
    for name in ("xgb", "iforest", "autoencoder"):
        print(f"Saved {MODELS_DIR / filenames[name]}")


def load_saved_models(data):
    filenames = MODEL_FILENAMES[data]
    return {
        "xgb": XGBModel.load(MODELS_DIR / filenames["xgb"]),
        "iforest": IsolationForestModel.load(MODELS_DIR / filenames["iforest"]),
        "autoencoder": AutoencoderModel.load(MODELS_DIR / filenames["autoencoder"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("seed", "full"), default="seed")
    args = parser.parse_args()

    transactions, features, labels = load_split(args.data, "train")
    models = fit_models(transactions, features, labels)
    save_models(models, args.data)


if __name__ == "__main__":
    main()
