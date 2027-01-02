import numpy as np
import pandas as pd
import pytest

from vaultwatch.models.train_full import (
    FEATURE_COLUMNS,
    load_split,
    create_model,
    validate_scores,
)


@pytest.fixture
def processed_dir(tmp_path):
    features = pd.DataFrame({
        column: [1.0, 2.0, 3.0, 4.0]
        for column in FEATURE_COLUMNS
    })

    features.insert(
        0, "txn_id", ["a", "b", "c", "d"]
    )

    # Deliberately shuffle labels to test ID alignment.
    labels = pd.DataFrame({
        "txn_id": ["d", "b", "a", "c"],
        "isFraud": [1, 0, 0, 1],
    })

    features.to_parquet(
        tmp_path / "features_train.parquet",
        index=False,
    )

    labels.to_parquet(
        tmp_path / "train.parquet",
        index=False,
    )

    return tmp_path


def test_load_split_aligns_labels(processed_dir):
    ids, X, y = load_split("train", processed_dir)

    assert ids.tolist() == ["a", "b", "c", "d"]
    assert y.tolist() == [0, 0, 1, 1]
    assert X.columns.tolist() == FEATURE_COLUMNS
    assert X.shape == (4, 29)


def test_rejects_wrong_schema(processed_dir):
    path = processed_dir / "features_train.parquet"

    rows = pd.read_parquet(path)
    rows["isFraud"] = 0
    rows.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="schema"):
        load_split("train", processed_dir)


def test_rejects_duplicate_ids(processed_dir):
    path = processed_dir / "features_train.parquet"

    rows = pd.read_parquet(path)
    rows.loc[1, "txn_id"] = "a"
    rows.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_split("train", processed_dir)


def test_rejects_unmatched_ids(processed_dir):
    path = processed_dir / "train.parquet"

    rows = pd.read_parquet(path)
    rows.loc[0, "txn_id"] = "unknown"
    rows.to_parquet(path, index=False)

    with pytest.raises(ValueError, match="unmatched"):
        load_split("train", processed_dir)


def test_rejects_invalid_split(processed_dir):
    with pytest.raises(ValueError):
        load_split("unknown", processed_dir)


def test_valid_scores():
    scores = validate_scores([0.0, 0.5, 1.0], 3)
    np.testing.assert_allclose(scores, [0, 0.5, 1])


@pytest.mark.parametrize(
    "scores",
    [
        [-0.1, 0.5],
        [0.5, 1.1],
        [np.nan, 0.5],
        [np.inf, 0.5],
    ],
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        validate_scores(scores, 2)


def test_wrong_prediction_count():
    with pytest.raises(ValueError):
        validate_scores([0.5], 2)


@pytest.mark.parametrize(
    "name",
    ["baseline", "xgb", "iforest", "autoencoder"],
)
def test_engineered_model_training(name, processed_dir):
    _, X, y = load_split("train", processed_dir)

    model = create_model(name)
    model.fit(X, y)

    scores = model.predict_score(X)

    validate_scores(scores, len(X))


@pytest.mark.parametrize("name", ["baseline", "xgb"])
def test_engineered_model_save_load(
    name, processed_dir, tmp_path
):
    _, X, y = load_split("train", processed_dir)

    model = create_model(name)
    model.fit(X, y)

    path = tmp_path / f"{name}.joblib"
    model.save(path)

    reloaded = type(model).load(path)

    np.testing.assert_allclose(
        model.predict_score(X),
        reloaded.predict_score(X),
    )
