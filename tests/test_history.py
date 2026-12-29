
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from vaultwatch.features.history import make_history_features


def sample_transactions():
    return pd.DataFrame({
        "step": [1, 5, 5, 10, 30],
        "nameOrig": ["C1", "C1", "C1", "C1", "C1"],
        "nameDest": ["C2", "C3", "C3", "C2", "C4"],
        "amount": [100, 200, 300, 800, 1000]
    })


def test_sender_average():
    features = make_history_features(sample_transactions())

    np.testing.assert_allclose(
        features["sender_avg_amount"],
        [0, 100, 100, 200, 350]
    )


def test_amount_vs_sender_average():
    features = make_history_features(sample_transactions())

    np.testing.assert_allclose(
        features["amount_vs_sender_avg"],
        [0, 2, 3, 4, 1000 / 350]
    )


def test_sender_last_24h():
    features = make_history_features(sample_transactions())

    assert features["sender_txns_last_24h"].tolist() == [
        0, 1, 1, 3, 1
    ]


def test_sender_has_history():
    features = make_history_features(sample_transactions())

    assert features["sender_has_history"].tolist() == [
        0, 1, 1, 1, 1
    ]


def test_new_destination():
    features = make_history_features(sample_transactions())

    assert features["dest_is_new"].tolist() == [
        1, 1, 1, 0, 1
    ]


def test_receiver_average():
    features = make_history_features(sample_transactions())

    np.testing.assert_allclose(
        features["receiver_avg_amount"],
        [0, 0, 0, 100, 0]
    )


def test_receiver_last_24h():
    features = make_history_features(sample_transactions())

    assert features["receiver_txns_last_24h"].tolist() == [
        0, 0, 0, 1, 0
    ]


def test_receiver_has_history():
    features = make_history_features(sample_transactions())

    assert features["receiver_has_history"].tolist() == [
        0, 0, 0, 1, 0
    ]


def test_same_hour_no_leakage():
    features = make_history_features(sample_transactions())

    assert features.iloc[1]["sender_avg_amount"] == 100
    assert features.iloc[2]["sender_avg_amount"] == 100

    assert features.iloc[1]["receiver_has_history"] == 0
    assert features.iloc[2]["receiver_has_history"] == 0


def test_future_transactions_do_not_affect_past():
    txns = sample_transactions()

    full = make_history_features(txns)
    partial = make_history_features(txns.iloc[:3])

    pd.testing.assert_frame_equal(
        full.iloc[:3],
        partial
    )


def test_history_across_splits():
    txns = sample_transactions()

    train = txns.iloc[:3]
    val = txns.iloc[3:4]
    test = txns.iloc[4:]

    full = make_history_features(txns)

    val_features = make_history_features(
        val,
        history=train
    )

    test_features = make_history_features(
        test,
        history=pd.concat([train, val])
    )

    pd.testing.assert_frame_equal(
        full.iloc[3:4],
        val_features
    )

    pd.testing.assert_frame_equal(
        full.iloc[4:],
        test_features
    )


def test_future_history_rejected():
    txns = sample_transactions()

    with pytest.raises(ValueError):
        make_history_features(
            txns.iloc[:3],
            history=txns.iloc[3:]
        )


def test_exact_24_hour_boundary():
    txns = pd.DataFrame({
        "step": [1, 25, 26],
        "nameOrig": ["C1", "C1", "C1"],
        "nameDest": ["C2", "C2", "C2"],
        "amount": [100, 200, 300]
    })

    features = make_history_features(txns)

    assert features["sender_txns_last_24h"].tolist() == [
        0, 1, 1
    ]

    assert features["receiver_txns_last_24h"].tolist() == [
        0, 1, 1
    ]


def test_independent_accounts():
    txns = pd.DataFrame({
        "step": [1, 2, 3],
        "nameOrig": ["C1", "C2", "C1"],
        "nameDest": ["C3", "C4", "C3"],
        "amount": [100, 500, 200]
    })

    features = make_history_features(txns)

    assert features["sender_avg_amount"].tolist() == [
        0, 0, 100
    ]

    assert features["sender_txns_last_24h"].tolist() == [
        0, 0, 1
    ]


def test_no_missing_or_infinite_values():
    features = make_history_features(sample_transactions())

    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()


def test_zero_historical_average():
    txns = sample_transactions()
    txns.loc[0, "amount"] = 0

    features = make_history_features(txns)

    assert features.iloc[1]["sender_has_history"] == 1
    assert features.iloc[1]["amount_vs_sender_avg"] == 0


def test_labels_do_not_affect_history():
    txns = sample_transactions()

    expected = make_history_features(txns)

    txns["isFraud"] = [1, 0, 1, 0, 1]
    txns["isFlaggedFraud"] = [0, 1, 0, 1, 0]

    actual = make_history_features(txns)

    pd.testing.assert_frame_equal(expected, actual)


def test_original_index_preserved():
    txns = sample_transactions()
    txns.index = [10, 20, 30, 40, 50]

    features = make_history_features(txns)

    assert features.index.equals(txns.index)
