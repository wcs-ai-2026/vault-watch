"""Train the three real models on the seed sample and save them to models_saved/.

Run from the repo root:
    PYTHONPATH=src python -m vaultwatch.ensemble.train
"""

import os
import sys
from pathlib import Path

# Avoids a libomp thread-pool crash when XGBoost loads on this Mac; must run before numpy/xgboost import.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from ..data.split import TRAIN_END
from ..features.features import make_features
from ..models.autoencoder import AutoencoderModel
from ..models.iforest import IsolationForestModel
from ..models.xgb import XGBModel

SEED_PATH = Path("data/seed/paysim_sample.parquet")
MODELS_DIR = Path("models_saved")


def main():
    transactions = pd.read_parquet(SEED_PATH)
    training_rows = transactions.loc[transactions["step"] <= TRAIN_END]
    labels = training_rows["isFraud"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    xgb_model = XGBModel()
    xgb_model.fit(training_rows, labels)
    xgb_model.save(MODELS_DIR / "xgb_seed.joblib")
    print(f"Saved {MODELS_DIR / 'xgb_seed.joblib'}")

    features = make_features(training_rows).drop(columns="txn_id")

    iforest_model = IsolationForestModel()
    iforest_model.fit(features, labels)
    iforest_model.save(MODELS_DIR / "iforest_seed.joblib")
    print(f"Saved {MODELS_DIR / 'iforest_seed.joblib'}")

    autoencoder_model = AutoencoderModel()
    autoencoder_model.fit(features, labels)
    autoencoder_model.save(MODELS_DIR / "autoencoder_seed.pt")
    print(f"Saved {MODELS_DIR / 'autoencoder_seed.pt'}")


if __name__ == "__main__":
    main()
