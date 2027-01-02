import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "experiment_candidate_features.py"
)

spec = importlib.util.spec_from_file_location(
    "candidate_features", SCRIPT
)

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

CandidateFeatures = module.CandidateFeatures


@pytest.fixture
def train():
    return pd.DataFrame({
        "type": ["TRANSFER", "TRANSFER", "CASH_IN"],
        "amount": [100.0, 300.0, 500.0],
        "oldbalanceOrg": [500.0, 500.0, 100.0],
        "newbalanceOrig": [400.0, 200.0, 600.0],
        "oldbalanceDest": [100.0, 100.0, 600.0],
        "newbalanceDest": [200.0, 400.0, 100.0],
        "nameDest": ["C1", "C2", "C3"],
    })


def test_candidate_schema(train):
    result = CandidateFeatures().fit(train).transform(train)

    assert result.columns.tolist() == module.CANDIDATES
    assert result.shape == (3, 5)
    assert result.index.equals(train.index)
    assert np.isfinite(result.to_numpy()).all()


def test_amount_median(train):
    result = CandidateFeatures().fit(train).transform(train)

    np.testing.assert_allclose(
        result["amount_vs_type_median"],
        [0.5, 1.5, 1.0],
    )


def test_amount_percentile(train):
    result = CandidateFeatures().fit(train).transform(train)

    np.testing.assert_allclose(
        result["amount_type_percentile"],
        [0.5, 1.0, 1.0],
    )


def test_correct_balance_directions(train):
    result = CandidateFeatures().fit(train).transform(train)

    assert result["sender_balance_error"].eq(0).all()
    assert result["receiver_balance_error"].eq(0).all()


def test_balance_discrepancies(train):
    transformer = CandidateFeatures().fit(train)

    txns = train.iloc[[0]].copy()
    txns["newbalanceOrig"] = 450.0
    txns["newbalanceDest"] = 150.0

    result = transformer.transform(txns)

    assert result["sender_balance_error"].iloc[0] == 50
    assert result["receiver_balance_error"].iloc[0] == 50


def test_merchant_balance_unavailable(train):
    transformer = CandidateFeatures().fit(train)

    txns = train.iloc[[0]].copy()
    txns["nameDest"] = "M123"
    txns["oldbalanceDest"] = 0.0
    txns["newbalanceDest"] = 0.0

    result = transformer.transform(txns)

    assert result["receiver_balance_error"].iloc[0] == 0


def test_round_amount(train):
    transformer = CandidateFeatures().fit(train)

    txns = pd.concat(
        [train.iloc[[0]]] * 4,
        ignore_index=True,
    )

    txns["amount"] = [1000.0, 2000.0, 1000.01, 0.0]

    result = transformer.transform(txns)

    assert result["round_amount_1000"].tolist() == [
        1, 1, 0, 0
    ]


def test_training_statistics_remain_frozen(train):
    transformer = CandidateFeatures().fit(train)

    txns = train.iloc[[0]].copy()
    txns["amount"] = 10000.0

    result = transformer.transform(txns)

    assert result["amount_vs_type_median"].iloc[0] == 50
    assert result["amount_type_percentile"].iloc[0] == 1
    assert transformer.type_medians["TRANSFER"] == 200


def test_unseen_type_fallback(train):
    transformer = CandidateFeatures().fit(train)

    txns = train.iloc[[0]].copy()
    txns["type"] = "UNKNOWN"
    txns["amount"] = 300.0

    result = transformer.transform(txns)

    assert result["amount_vs_type_median"].iloc[0] == 1

    assert result["amount_type_percentile"].iloc[0] == (
        pytest.approx(2 / 3)
    )


def test_label_independence(train):
    transformer = CandidateFeatures().fit(train)

    first = train.assign(isFraud=0, isFlaggedFraud=0)
    second = train.assign(isFraud=1, isFlaggedFraud=1)

    pd.testing.assert_frame_equal(
        transformer.transform(first),
        transformer.transform(second),
    )


def test_zero_median_safe_division(train):
    train = train.copy()
    train["amount"] = 0.0

    result = CandidateFeatures().fit(train).transform(train)

    assert result["amount_vs_type_median"].eq(0).all()
    assert np.isfinite(result.to_numpy()).all()
