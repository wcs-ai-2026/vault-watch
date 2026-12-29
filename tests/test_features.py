import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from vaultwatch.features.features import make_features


def sample_transactions():
    return pd.DataFrame({
        "step": [23, 24, 25],
        "type": ["TRANSFER", "PAYMENT", "CASH_IN"],
        "amount": [1000.0, 100.0, 500.0],
        "oldbalanceOrg": [1000.0, 500.0, 0.0],
        "newbalanceOrig": [0.0, 400.0, 500.0],
        "oldbalanceDest": [200.0, 0.0, 1000.0],
        "newbalanceDest": [1200.0, 0.0, 500.0],
        "nameOrig": ["C1", "C2", "C3"],
        "nameDest": ["C4", "M1", "C5"],
        "isFraud": [1, 0, 0],
        "isFlaggedFraud": [0, 0, 0]
    })


def test_feature_shape():
    features = make_features(sample_transactions())
    assert features.shape == (3, 30)


def test_balance_drained():
    features = make_features(sample_transactions())
    assert features["balance_drained"].tolist() == [1, 0, 0]


def test_balance_change():
    features = make_features(sample_transactions())

    assert features["orig_balance_change"].tolist() == [
        -1000, -100, 500
    ]


def test_depletion_ratio():
    features = make_features(sample_transactions())

    np.testing.assert_allclose(
        features["orig_balance_depletion_ratio"],
        [1.0, 0.2, 0.0]
    )


def test_amount_to_balance_ratio():
    features = make_features(sample_transactions())

    np.testing.assert_allclose(
        features["amount_to_balance_ratio"],
        [1.0, 0.2, 0.0]
    )


def test_no_missing_or_infinite_values():
    features = make_features(sample_transactions())

    assert not features.isna().any().any()

    numeric = features.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy()).all()


def test_no_label_leakage():
    features = make_features(sample_transactions())

    excluded = [
        "isFraud",
        "isFlaggedFraud",
        "nameOrig",
        "nameDest"
    ]

    for column in excluded:
        assert column not in features.columns


def test_one_hot_encoding():
    features = make_features(sample_transactions())

    assert features["type_TRANSFER"].tolist() == [1, 0, 0]
    assert features["type_PAYMENT"].tolist() == [0, 1, 0]
    assert features["type_CASH_IN"].tolist() == [0, 0, 1]

    type_columns = [
        col for col in features.columns
        if col.startswith("type_")
    ]

    assert (features[type_columns].sum(axis=1) == 1).all()


def test_hour_of_day():
    features = make_features(sample_transactions())

    assert features["hour_of_day"].tolist() == [23, 0, 1]


def test_destination_balance_availability():
    features = make_features(sample_transactions())

    assert features["dest_balance_available"].tolist() == [
        1, 0, 1
    ]


def test_transaction_ids():
    features = make_features(sample_transactions())

    assert features["txn_id"].is_unique

    assert features["txn_id"].tolist() == [
        "seed-000000",
        "seed-000001",
        "seed-000002"
    ]
def test_existing_transaction_ids_preserved():
    txns = sample_transactions()

    txns["txn_id"] = ["txn-001", "txn-002", "txn-003"]

    features = make_features(txns)

    assert features["txn_id"].equals(txns["txn_id"])


def test_single_transaction_matches_batch():
    txns = sample_transactions()

    txns["txn_id"] = ["txn-001", "txn-002", "txn-003"]

    batch_features = make_features(txns)

    single_features = make_features(txns.iloc[[0]])

    pd.testing.assert_frame_equal(
        batch_features.iloc[[0]],
        single_features
    )


def test_features_without_fraud_labels():
    txns = sample_transactions()

    expected = make_features(txns)

    txns = txns.drop(
        columns=["isFraud", "isFlaggedFraud"]
    )

    actual = make_features(txns)

    pd.testing.assert_frame_equal(expected, actual)


def test_features_independent_of_fraud_labels():
    txns = sample_transactions()

    expected = make_features(txns)

    txns["isFraud"] = 1 - txns["isFraud"]
    txns["isFlaggedFraud"] = 1 - txns["isFlaggedFraud"]

    actual = make_features(txns)

    pd.testing.assert_frame_equal(expected, actual)


def test_frozen_feature_schema():
    expected_columns = [
        "txn_id",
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
        "receiver_has_history"
    ]

    txns = sample_transactions()
    features = make_features(txns)

    assert features.columns.tolist() == expected_columns
