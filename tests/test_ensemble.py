"""Tests for ensemble weight/threshold tuning. No trained models needed."""

import json

import numpy as np
import pytest

from vaultwatch.ensemble import tune, train
from vaultwatch.ensemble.combine import CONFIG_PATH, MODEL_NAMES, load_config


def test_weight_grid_sums_to_one_with_a_floor():
    for weights in tune.weight_grid():
        assert sum(weights.values()) == pytest.approx(1.0)
        for name in MODEL_NAMES:
            assert weights[name] >= 0.05 - 1e-9


def test_best_threshold_picks_most_recall_at_80_precision():
    # 10 fraud, 10 normal; scores separate them except two normal rows mixed in near the top.
    scores = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1,
                        0.95, 0.85, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0, -0.1, -0.2])
    labels = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    result = tune.best_threshold(scores, labels, min_precision=0.80)
    assert result is not None
    assert result["precision"] >= 0.80
    # Flagging the top 12 scores (all 10 fraud plus the two mixed-in normal rows at
    # 0.95 and 0.85) gives precision 10/12 and catches every fraud row; the next cut
    # up drops precision below 0.8.
    assert result["frauds_caught"] == 10
    assert result["recall"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(10 / 12)


def test_best_threshold_returns_none_when_unreachable():
    scores = np.array([1.0, 0.9, 0.8, 0.1])
    labels = np.array([0, 0, 0, 1])  # the one fraud row is ranked last; best precision is 1/4
    assert tune.best_threshold(scores, labels, min_precision=0.80) is None


def test_choose_weights_favors_the_good_model():
    rng = np.random.default_rng(0)
    n_normal, n_fraud = 200, 20
    labels = np.array([0] * n_normal + [1] * n_fraud)

    good = np.concatenate([rng.uniform(0, 0.3, n_normal), rng.uniform(0.7, 1.0, n_fraud)])
    noisy_a = rng.uniform(0, 1, n_normal + n_fraud)
    noisy_b = rng.uniform(0, 1, n_normal + n_fraud)

    scores = {"xgb": good, "iforest": noisy_a, "autoencoder": noisy_b}
    chosen = tune.choose_weights(scores, labels)
    assert chosen is not None
    weights, result, average_precision = chosen
    assert weights["xgb"] == max(weights.values())


def test_config_json_weights_and_threshold_are_valid():
    if not CONFIG_PATH.is_file():
        pytest.skip("config.json has not been generated yet")
    config = json.loads(CONFIG_PATH.read_text())
    for entry in config.values():
        weights = entry["weights"]
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert 0 <= entry["threshold"] <= 1


def test_missing_config_entry_names_the_tune_command():
    with pytest.raises(ValueError, match="python -m vaultwatch.ensemble.tune"):
        load_config(data="does-not-exist")


def test_split_loader_refuses_test_split():
    with pytest.raises(ValueError):
        train.load_split("seed", "test")


def test_stubs_still_give_the_placeholder_risk_and_flag():
    txn = {
        "txn_id": "t1", "type": "PAYMENT", "amount": 60.0,
        "oldbalanceOrg": 5000.0, "newbalanceOrig": 4940.0,
        "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
        "nameOrig": "C1", "nameDest": "M1", "step": 1,
    }
    from vaultwatch import stubs

    result = stubs.score_transaction(txn)
    assert result["risk_score"] == pytest.approx(0.8)
    assert result["flagged"] is True
