"""Combine the three model scores into one risk score."""

import json
import math
from pathlib import Path

MODEL_NAMES = ("xgb", "iforest", "autoencoder")

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
TUNE_COMMAND = "PYTHONPATH=src python -m vaultwatch.ensemble.tune"


def load_config(data="seed"):
    """Read the tuned weights and threshold chosen by `tune.py` for `data`."""
    tune_command = f"{TUNE_COMMAND} --data {data}"
    if not CONFIG_PATH.is_file():
        raise ValueError(f"Missing {CONFIG_PATH}. Run `{tune_command}` to create it.")
    config = json.loads(CONFIG_PATH.read_text())
    if data not in config:
        raise ValueError(f"No '{data}' entry in {CONFIG_PATH}. Run `{tune_command}` to create it.")
    return config[data]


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
