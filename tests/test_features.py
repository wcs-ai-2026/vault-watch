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


# VW-27: Complete feature-column coverage


def test_raw_amount():
    features = make_features(sample_transactions())

    assert features["amount"].tolist() == [
        1000.0, 100.0, 500.0
    ]


def test_log_amount():
    features = make_features(sample_transactions())

    np.testing.assert_allclose(
        features["log_amount"],
        np.log1p([1000.0, 100.0, 500.0])
    )


def test_raw_balance_columns():
    features = make_features(sample_transactions())

    expected = {
        "oldbalanceOrg": [1000, 500, 0],
        "newbalanceOrig": [0, 400, 500],
        "oldbalanceDest": [200, 0, 1000],
        "newbalanceDest": [1200, 0, 500],
    }

    for column, values in expected.items():
        np.testing.assert_allclose(
            features[column], values
        )


def test_destination_balance_change():
    features = make_features(sample_transactions())

    assert features["dest_balance_change"].tolist() == [
        1000, 0, -500
    ]


def test_origin_balance_zero():
    features = make_features(sample_transactions())

    assert features["orig_balance_zero"].tolist() == [
        0, 0, 1
    ]


def test_hour_sine():
    txns = sample_transactions()
    txns["step"] = [24, 30, 42]

    features = make_features(txns)

    np.testing.assert_allclose(
        features["hour_sin"],
        [0, 1, -1],
        atol=1e-10
    )


def test_hour_cosine():
    txns = sample_transactions()
    txns["step"] = [24, 30, 36]

    features = make_features(txns)

    np.testing.assert_allclose(
        features["hour_cos"],
        [1, 0, -1],
        atol=1e-10
    )


def test_all_transaction_types():
    txns = pd.concat(
        [sample_transactions().iloc[[0]]] * 5,
        ignore_index=True
    )

    types = [
        "CASH_IN",
        "CASH_OUT",
        "DEBIT",
        "PAYMENT",
        "TRANSFER"
    ]

    txns["type"] = types

    features = make_features(txns)

    columns = [f"type_{name}" for name in types]

    np.testing.assert_array_equal(
        features[columns].to_numpy(),
        np.eye(5, dtype=int)
    )


def test_absent_transaction_types():
    txns = sample_transactions()
    txns["type"] = "TRANSFER"

    features = make_features(txns)

    for name in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT"]:
        assert features[f"type_{name}"].eq(0).all()

    assert features["type_TRANSFER"].eq(1).all()


def test_zero_transaction_amount():
    txns = sample_transactions()
    txns["amount"] = 0.0

    features = make_features(txns)

    assert features["amount"].eq(0).all()
    assert features["log_amount"].eq(0).all()
    assert features["amount_to_balance_ratio"].eq(0).all()


def test_balance_increase_negative_depletion():
    txns = sample_transactions().iloc[[2]].copy()

    txns["oldbalanceOrg"] = 100.0
    txns["newbalanceOrig"] = 600.0

    features = make_features(txns)

    assert features["orig_balance_change"].iloc[0] == 500
    assert features["orig_balance_depletion_ratio"].iloc[0] == -5
    assert features["balance_drained"].iloc[0] == 0


def test_nonconsecutive_index_preserved():
    txns = sample_transactions()
    txns.index = [10, 30, 50]

    features = make_features(txns)

    assert features.index.equals(txns.index)

    assert features["txn_id"].tolist() == [
        "seed-000010",
        "seed-000030",
        "seed-000050"
    ]

    assert features["amount"].tolist() == [
        1000.0, 100.0, 500.0
    ]


def history_transactions():
    txns = pd.concat(
        [sample_transactions().iloc[[0]]] * 5,
        ignore_index=True
    )

    txns["step"] = [1, 5, 5, 10, 30]
    txns["nameOrig"] = ["C1"] * 5
    txns["nameDest"] = ["C2", "C3", "C3", "C2", "C4"]
    txns["amount"] = [100, 200, 300, 800, 1000]

    return txns


def test_all_history_columns_in_make_features():
    features = make_features(history_transactions())

    expected = {
        "sender_avg_amount": [0, 100, 100, 200, 350],
        "amount_vs_sender_avg": [0, 2, 3, 4, 1000 / 350],
        "sender_txns_last_24h": [0, 1, 1, 3, 1],
        "sender_has_history": [0, 1, 1, 1, 1],
        "dest_is_new": [1, 1, 1, 0, 1],
        "receiver_avg_amount": [0, 0, 0, 100, 0],
        "receiver_txns_last_24h": [0, 0, 0, 1, 0],
        "receiver_has_history": [0, 0, 0, 1, 0],
    }

    for column, values in expected.items():
        np.testing.assert_allclose(
            features[column],
            values,
            err_msg=f"Incorrect values for {column}"
        )


def test_make_features_with_external_history():
    txns = history_transactions()

    train = txns.iloc[:3]
    val = txns.iloc[3:4]
    test = txns.iloc[4:]

    history_columns = [
        "step", "nameOrig", "nameDest", "amount"
    ]

    full = make_features(txns)

    val_features = make_features(
        val,
        history=train[history_columns]
    )

    test_features = make_features(
        test,
        history=pd.concat([train, val])[history_columns]
    )

    pd.testing.assert_frame_equal(
        full.iloc[3:4], val_features
    )

    pd.testing.assert_frame_equal(
        full.iloc[4:], test_features
    )


def test_make_features_future_independence():
    txns = history_transactions()

    full = make_features(txns)
    partial = make_features(txns.iloc[:3])

    pd.testing.assert_frame_equal(
        full.iloc[:3], partial
    )


def test_make_features_rejects_future_history():
    import pytest

    txns = history_transactions()

    with pytest.raises(ValueError):
        make_features(
            txns.iloc[:3],
            history=txns.iloc[3:]
        )


def test_history_integration_preserves_index():
    txns = history_transactions()
    txns.index = [10, 30, 50, 70, 90]

    features = make_features(txns)

    assert features.index.equals(txns.index)

    np.testing.assert_allclose(
        features["sender_avg_amount"],
        [0, 100, 100, 200, 350]
    )

    assert features["txn_id"].tolist() == [
        "seed-000010",
        "seed-000030",
        "seed-000050",
        "seed-000070",
        "seed-000090"
    ]
