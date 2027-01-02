import numpy as np
import pandas as pd
import pytest

from vaultwatch.evaluation.evaluate import (
    calculate_metrics,
    load_predictions,
    select_threshold,
    evaluate_split,
)

from vaultwatch.models.train_full import MODEL_NAMES


def test_perfect_predictions():
    result = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        0.5,
    )

    assert result["precision"] == 1
    assert result["recall"] == 1
    assert result["f1"] == 1
    assert result["pr_auc"] == 1
    assert result["roc_auc"] == 1
    assert result["both_targets_met"]


def test_confusion_matrix():
    result = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.2, 0.9],
        0.5,
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 1
    assert result["true_negatives"] == 1
    assert result["false_negatives"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert not result["both_targets_met"]


def test_strict_threshold():
    result = calculate_metrics(
        [0, 1],
        [0.5, 0.6],
        0.5,
    )

    assert result["false_positives"] == 0
    assert result["true_positives"] == 1


def test_no_alerts():
    result = calculate_metrics(
        [0, 1],
        [0.1, 0.2],
        0.9,
    )

    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["f1"] == 0


def test_invalid_scores():
    with pytest.raises(ValueError):
        calculate_metrics(
            [0, 1],
            [0.2, np.nan],
            0.5,
        )


def test_validation_threshold_selection():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    config = select_threshold(scores, y)

    result = calculate_metrics(
        y, scores, config["threshold"]
    )

    assert result["precision"] >= 0.8
    assert result["recall"] == 1
    assert config["precision_constraint_met"]


def test_threshold_fallback():
    y = np.array([0, 0, 0, 1])
    scores = np.array([0.9, 0.8, 0.7, 0.1])

    config = select_threshold(scores, y)

    assert config["threshold"] == 0.5
    assert not config["precision_constraint_met"]


@pytest.fixture
def evaluation_files(tmp_path):
    processed = tmp_path / "processed"
    output = tmp_path / "output"

    processed.mkdir()
    (output / "predictions").mkdir(parents=True)

    labels = pd.DataFrame({
        "txn_id": ["a", "b", "c", "d"],
        "isFraud": [0, 0, 1, 1],
    })

    labels.to_parquet(
        processed / "val.parquet",
        index=False,
    )

    for name in MODEL_NAMES:
        predictions = pd.DataFrame({
            "txn_id": ["d", "b", "a", "c"],
            "score": [0.9, 0.2, 0.1, 0.8],
        })

        predictions.to_csv(
            output / "predictions" / f"{name}_val.csv",
            index=False,
        )

    return processed, output


def test_prediction_alignment(evaluation_files):
    processed, output = evaluation_files

    ids, y, scores = load_predictions(
        "val", processed, output
    )

    assert ids.tolist() == ["a", "b", "c", "d"]
    assert y.tolist() == [0, 0, 1, 1]

    for name in MODEL_NAMES:
        np.testing.assert_allclose(
            scores[name],
            [0.1, 0.2, 0.8, 0.9],
        )


def test_duplicate_prediction_ids(evaluation_files):
    processed, output = evaluation_files

    path = output / "predictions" / "xgb_val.csv"

    predictions = pd.read_csv(path)
    predictions.loc[0, "txn_id"] = "b"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        load_predictions("val", processed, output)


def test_missing_predictions(evaluation_files):
    processed, output = evaluation_files

    path = output / "predictions" / "xgb_val.csv"

    predictions = pd.read_csv(path).iloc[:-1]
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError, match="row count"):
        load_predictions("val", processed, output)


def test_unmatched_prediction_ids(evaluation_files):
    processed, output = evaluation_files

    path = output / "predictions" / "xgb_val.csv"

    predictions = pd.read_csv(path)
    predictions.loc[0, "txn_id"] = "unknown"
    predictions.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_predictions("val", processed, output)


def test_rejects_test_tuned_configuration():
    with pytest.raises(ValueError, match="validation"):
        evaluate_split(
            "test",
            {"tuned_on": "test"},
        )


def test_frozen_configuration(evaluation_files):
    processed, output = evaluation_files

    config = {
        "tuned_on": "val",
        "models": {
            name: {"threshold": 0.5}
            for name in MODEL_NAMES
        },
        "ensemble": {
            "weights": {
                "xgb": 0.5,
                "iforest": 0.25,
                "autoencoder": 0.25,
            },
            "threshold": 0.5,
        },
    }

    results = evaluate_split(
        "val", config, processed, output
    )

    assert results["ensemble"]["precision"] == 1
    assert results["ensemble"]["recall"] == 1
    assert results["ensemble"]["threshold"] == 0.5
