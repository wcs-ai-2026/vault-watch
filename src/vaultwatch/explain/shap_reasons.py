from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from ..models.xgb import XGBModel


# Locate the saved model relative to the project root.
MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "models_saved"
    / "xgb_seed.joblib"
)

# Use readable labels for the model's numeric inputs.
FEATURE_LABELS = {
    "amount": "Transaction amount",
    "oldbalanceOrg": "Sender balance before the transaction",
    "newbalanceOrig": "Sender balance after the transaction",
    "oldbalanceDest": "Receiver balance before the transaction",
    "newbalanceDest": "Receiver balance after the transaction",
}


# Load the model and create its explainer once, then reuse them.
@lru_cache(maxsize=1)
def load_explainer():
    model = XGBModel.load(MODEL_PATH)
    columns = list(model.booster.get_booster().feature_names)
    explainer = shap.TreeExplainer(
        model.booster,
        model_output="raw",
        feature_perturbation="tree_path_dependent",
    )
    return explainer, columns


# Describe the observed feature without inventing account history.
def describe_feature(name, value):
    if name.startswith("type_"):
        transaction_type = name.removeprefix("type_").replace("_", " ")
        if value == 1:
            return f"Transaction type is {transaction_type}"
        return f"Transaction type is not {transaction_type}"

    label = FEATURE_LABELS.get(name, name.replace("_", " "))
    return f"{label}: {value:,.2f}"


# Explain one transaction using the two dictionaries required by the contract.
def explain(features, model_scores):
    # This version explains XGBoost only; other model scores are not SHAP inputs.
    if "xgb" not in model_scores:
        raise ValueError("model_scores must include an 'xgb' score.")

    explainer, columns = load_explainer()

    # Select the trained model's inputs in their original order.
    missing = [name for name in columns if name not in features]
    if missing:
        raise ValueError(f"Missing XGBoost features: {missing}")

    row = pd.DataFrame(
        [[features[name] for name in columns]],
        columns=columns,
        dtype=float,
    )
    if not np.isfinite(row.to_numpy()).all():
        raise ValueError("XGBoost features must contain finite numbers.")

    # Calculate each feature's contribution to this prediction.
    # Impacts are in log-odds units, not percentages.
    impacts = np.asarray(explainer(row).values[0], dtype=float)

    # Keep the strongest positive contributions, up to three.
    ranked = sorted(
        range(len(columns)),
        key=lambda index: impacts[index],
        reverse=True,
    )
    reasons = []
    for index in ranked:
        impact = float(impacts[index])
        if impact <= 0:
            continue

        name = columns[index]
        value = float(row.iloc[0, index])
        reasons.append({
            "feature": name,
            "value": value,
            "impact": impact,
            "text": describe_feature(name, value),
        })
        if len(reasons) == 3:
            break

    # Return reasons and a short sentence in the agreed format.
    if reasons:
        details = "; ".join(reason["text"] for reason in reasons)
        sentence = (
            "These features pushed XGBoost's fraud prediction higher: "
            + details + "."
        )
    else:
        sentence = "No features increased XGBoost's fraud prediction above its baseline."

    return {"reasons": reasons, "sentence": sentence}