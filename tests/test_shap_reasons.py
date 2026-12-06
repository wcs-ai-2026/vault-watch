import json

import numpy as np
import pytest
import shap

from vaultwatch.explain import shap_reasons
from vaultwatch.models.xgb import XGBModel, prepare_features


# Train a small model and give the explanation code this test model.
@pytest.fixture
def explanation_case(toy_transactions, monkeypatch):
    model = XGBModel(n_estimators=20).fit(
        toy_transactions, toy_transactions["isFraud"]
    )
    explainer = shap.TreeExplainer(
        model.booster,
        model_output="raw",
        feature_perturbation="tree_path_dependent",
    )
    columns = list(model.booster.get_booster().feature_names)
    monkeypatch.setattr(
        shap_reasons, "load_explainer", lambda: (explainer, columns)
    )

    # Use one fraud example with the same encoded inputs as the trained model.
    transaction = toy_transactions.loc[
        toy_transactions["isFraud"] == 1
    ].head(1)
    row = prepare_features(transaction)
    features = row.iloc[0].to_dict()
    scores = {"xgb": float(model.predict_score(transaction)[0])}
    return features, scores, row, explainer


# Check the agreed keys, numeric values, and JSON compatibility.
def test_explanation_matches_contract(explanation_case):
    features, scores, _, _ = explanation_case
    result = shap_reasons.explain(features, scores)

    assert set(result) == {"reasons", "sentence"}
    assert isinstance(result["reasons"], list)
    assert 1 <= len(result["reasons"]) <= 3
    assert isinstance(result["sentence"], str)
    assert result["sentence"]

    for reason in result["reasons"]:
        assert set(reason) == {"feature", "value", "impact", "text"}
        assert reason["feature"] in features
        assert isinstance(reason["value"], float)
        assert reason["value"] == features[reason["feature"]]
        assert isinstance(reason["impact"], float)
        assert reason["impact"] > 0
        assert isinstance(reason["text"], str)
        assert reason["text"]

    json.dumps(result, allow_nan=False)


# Compare the returned reasons against SHAP's actual positive contributions.
def test_reasons_match_top_positive_shap_values(explanation_case):
    features, scores, row, explainer = explanation_case
    impacts = explainer(row).values[0]
    expected = sorted(
        [
            (name, float(impact))
            for name, impact in zip(row.columns, impacts)
            if impact > 0
        ],
        key=lambda item: item[1],
        reverse=True,
    )[:3]

    reasons = shap_reasons.explain(features, scores)["reasons"]

    assert [reason["feature"] for reason in reasons] == [
        name for name, _ in expected
    ]
    np.testing.assert_allclose(
        [reason["impact"] for reason in reasons],
        [impact for _, impact in expected],
    )


# Extra engineered features must not change the XGBoost explanation.
def test_extra_features_are_ignored(explanation_case):
    features, scores, _, _ = explanation_case
    original = shap_reasons.explain(features, scores)
    extended = dict(features, balance_drained=1, hour_of_day=12)

    assert shap_reasons.explain(extended, scores) == original


# Missing model inputs should produce a clear error.
def test_missing_feature_is_rejected(explanation_case):
    features, scores, _, _ = explanation_case
    features = features.copy()
    features.pop("amount")

    with pytest.raises(ValueError, match="Missing XGBoost features"):
        shap_reasons.explain(features, scores)


# Invalid numeric inputs should be rejected before SHAP runs.
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_nonfinite_feature_is_rejected(explanation_case, invalid_value):
    features, scores, _, _ = explanation_case
    features = dict(features, amount=invalid_value)

    with pytest.raises(ValueError, match="finite"):
        shap_reasons.explain(features, scores)


# The contract input must identify the XGBoost score.
def test_missing_xgb_score_is_rejected(explanation_case):
    features, _, _, _ = explanation_case

    with pytest.raises(ValueError, match="xgb"):
        shap_reasons.explain(features, {})