"""Deterministic stand-ins for the live model and explanation integrations."""

import numpy as np

from .features.features import make_features


class StubModel:
    def __init__(self, score):
        self.score = score

    def predict_score(self, features):
        return np.full(len(features), self.score)


MODELS = {
    "xgb": StubModel(0.9),
    "iforest": StubModel(0.8),
    "autoencoder": StubModel(0.7),
}


def explain(features, model_scores):
    reasons = [
        ("amount", "Transaction amount"),
        ("balance_drained", "Whether the sender's balance went to zero"),
        ("hour_of_day", "Hour of the simulated transaction"),
    ]
    return {
        "reasons": [
            {"feature": name, "value": float(features[name]), "impact": 0.0, "text": text}
            for name, text in reasons
        ],
        "sentence": "Flagged by the placeholder model scores for the pipeline demo.",
    }


def score_transaction(txn):
    from .stream.live import score_transaction as score

    return score(txn, models=MODELS, explainer=explain, feature_builder=make_features)
