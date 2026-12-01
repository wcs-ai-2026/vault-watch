"""Combine the three model scores into one risk score."""

import math

MODEL_NAMES = ("xgb", "iforest", "autoencoder")


def combine_scores(model_scores, *, weights=None):
    scores = [float(model_scores[name]) for name in MODEL_NAMES]
    if any(not 0 <= score <= 1 for score in scores):
        raise ValueError("Model scores must be between 0 and 1")
    if weights is None:
        return math.fsum(scores) / len(scores)

    values = [float(weights[name]) for name in MODEL_NAMES]
    if any(not math.isfinite(weight) or weight < 0 for weight in values):
        raise ValueError("Ensemble weights must be finite and nonnegative")
    scale = max(values)
    if scale == 0:
        raise ValueError("At least one ensemble weight must be positive")
    normalized = [weight / scale for weight in values]
    return math.fsum(score * weight for score, weight in zip(scores, normalized)) / math.fsum(normalized)
