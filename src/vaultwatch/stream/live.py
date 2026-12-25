"""Score a single transaction and build a dashboard record."""

import math
from time import perf_counter

import numpy as np
import pandas as pd

from ..ensemble.combine import MODEL_NAMES, combine_scores
from ..features.features import TRANSACTION_TYPES, make_features
from . import pipeline

DEFAULT_THRESHOLD = 0.75
BALANCE_FIELDS = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")

_pipeline_models = None  # loaded lazily by score_transaction(), cached after the first call


def _load_pipeline_models():
    global _pipeline_models
    if _pipeline_models is None:
        _pipeline_models = pipeline.load_models()
    return _pipeline_models


def score_transaction(
    txn, *, models=None, explainer=None, feature_builder=make_features,
    threshold=DEFAULT_THRESHOLD, weights=None,
):
    if models is None and explainer is None:
        models = _load_pipeline_models()
        explainer = pipeline.explain
    start = perf_counter()
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    txn_id = txn["txn_id"]
    txn_type = txn["type"]
    if not isinstance(txn_id, str) or not txn_id.strip():
        raise ValueError("Missing transaction ID")
    if txn_type not in TRANSACTION_TYPES:
        raise ValueError("Unknown transaction type")
    if not isinstance(txn["nameDest"], str) or not txn["nameDest"].strip():
        raise ValueError("Missing destination account")
    numeric = {name: float(txn[name]) for name in ("step", "amount", *BALANCE_FIELDS)}
    if any(not math.isfinite(value) or value < 0 for value in numeric.values()):
        raise ValueError("Steps, amounts and balances must be finite and nonnegative")
    if not numeric["step"].is_integer():
        raise ValueError("Step must be a whole number")
    step = int(numeric.pop("step"))
    row = dict(txn, **numeric)
    row["step"] = step
    for name in ("isFraud", "isFlaggedFraud", "is_fraud", "scenario"):
        row.pop(name, None)
    features = feature_builder(pd.DataFrame([row])).drop(columns="txn_id")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Transaction produced non-finite features")
    model_scores = {}
    for name in MODEL_NAMES:
        score, = models[name].predict_score(features)
        model_scores[name] = float(score)

    risk_score = combine_scores(model_scores, weights=weights)
    flagged = risk_score > threshold
    explanation = (
        explainer(features.iloc[0].to_dict(), model_scores)
        if flagged else {"reasons": [], "sentence": ""}
    )
    is_fraud = txn.get("isFraud", txn.get("is_fraud"))
    scenario = txn.get("scenario")
    return {
        "txn_id": txn_id,
        "step": step,
        "type": txn_type,
        "amount": numeric["amount"],
        "risk_score": risk_score,
        "model_scores": model_scores,
        "flagged": flagged,
        "reasons": explanation["reasons"][:3],
        "sentence": explanation["sentence"],
        "is_fraud": None if pd.isna(is_fraud) else int(is_fraud),
        "scenario": None if pd.isna(scenario) else scenario,
        "latency_ms": (perf_counter() - start) * 1000,
    }
