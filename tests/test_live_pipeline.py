"""Tests for the real-model pipeline wired into stream.live."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from vaultwatch.features.features import make_features
from vaultwatch.models.iforest import IsolationForestModel
from vaultwatch.models.xgb import XGBModel
from vaultwatch.stream import pipeline
from vaultwatch.stream.live import score_transaction


def _with_ids(transactions):
    transactions = transactions.copy()
    transactions["txn_id"] = [f"toy-{i:05d}" for i in transactions.index]
    transactions["nameOrig"] = [f"C{i}" for i in transactions.index]
    transactions["nameDest"] = [f"M{i}" for i in transactions.index]
    return transactions


def test_xgb_adapter_matches_xgbmodel(toy_transactions):
    transactions = _with_ids(toy_transactions)
    model = XGBModel(n_estimators=20).fit(transactions, transactions["isFraud"])

    direct = model.predict_score(transactions)
    features = make_features(transactions).drop(columns="txn_id")
    adapted = pipeline.XGBAdapter(model).predict_score(features)

    np.testing.assert_allclose(adapted, direct)


def test_risk_score_is_the_average_of_model_scores(toy_transactions):
    transactions = _with_ids(toy_transactions)
    labels = transactions["isFraud"]

    xgb_model = XGBModel(n_estimators=20).fit(transactions, labels)
    features = make_features(transactions).drop(columns="txn_id")
    iforest_model = IsolationForestModel().fit(features, labels)

    models = {
        "xgb": pipeline.XGBAdapter(xgb_model),
        "iforest": iforest_model,
        "autoencoder": _ConstantModel(0.5),
    }

    txn = transactions.iloc[0].to_dict()
    result = score_transaction(txn, models=models, explainer=lambda f, s: {"reasons": [], "sentence": ""})

    assert result["risk_score"] == pytest.approx(sum(result["model_scores"].values()) / 3)


class _ConstantModel:
    def __init__(self, score):
        self.score = score

    def predict_score(self, features):
        return np.full(len(features), self.score)


def test_missing_model_file_names_the_training_command(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="python -m vaultwatch.ensemble.train"):
        pipeline.load_models()


def test_stubs_work_without_trained_models(tmp_path):
    # Run with cwd pointing at an empty directory, so "models_saved/" does not exist,
    # same as on a teammate's laptop before they have run the training script.
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src_dir), OMP_NUM_THREADS="1")
    script = (
        "import vaultwatch.stream.live; "
        "from vaultwatch.stubs import score_transaction; "
        "txn = {"
        "'txn_id': 't1', 'type': 'PAYMENT', 'amount': 60.0, "
        "'oldbalanceOrg': 5000.0, 'newbalanceOrig': 4940.0, "
        "'oldbalanceDest': 0.0, 'newbalanceDest': 0.0, "
        "'nameOrig': 'C1', 'nameDest': 'M1', 'step': 1,"
        "}; "
        "result = score_transaction(txn); "
        "assert result['txn_id'] == 't1'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_importing_live_does_not_import_stubs():
    env = dict(os.environ, PYTHONPATH="src", OMP_NUM_THREADS="1")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, vaultwatch.stream.live; "
            "assert 'vaultwatch.stubs' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
