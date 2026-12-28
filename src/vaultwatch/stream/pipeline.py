"""Load the real trained models and explainer for the live pipeline."""

import os
import sys
from pathlib import Path

# Avoids a libomp thread-pool crash when XGBoost loads on this Mac; must run before numpy/xgboost import.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

MODELS_DIR = Path("models_saved")
TRAIN_COMMAND = "PYTHONPATH=src python -m vaultwatch.ensemble.train"

MODEL_FILENAMES = {
    "seed": {"xgb": "xgb_seed.joblib", "iforest": "iforest_seed.joblib", "autoencoder": "autoencoder_seed.pt"},
    "full": {"xgb": "xgb.joblib", "iforest": "iforest.joblib", "autoencoder": "autoencoder.pt"},
}


class XGBAdapter:
    """Scores already-encoded make_features() output with a trained XGBModel.

    XGBModel.predict_score() calls prepare_features() internally, which expects
    a raw string `type` column. make_features() has already one-hot encoded
    `type` into `type_<TYPE>` columns, so this adapter reindexes to the
    booster's own feature names and calls the booster directly.
    """

    def __init__(self, model):
        self.model = model
        self.feature_names = model.booster.get_booster().feature_names

    def predict_score(self, features):
        return self.model.booster.predict_proba(features[self.feature_names])[:, 1]


def _require(path, data):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing model file {path}. Run `{TRAIN_COMMAND} --data {data}` to create it."
        )
    return path


def load_models(data="seed"):
    from ..explain import shap_reasons
    from ..models.autoencoder import AutoencoderModel
    from ..models.iforest import IsolationForestModel
    from ..models.xgb import XGBModel

    filenames = MODEL_FILENAMES[data]
    xgb_path = _require(MODELS_DIR / filenames["xgb"], data)
    xgb_model = XGBModel.load(xgb_path)
    iforest_model = IsolationForestModel.load(_require(MODELS_DIR / filenames["iforest"], data))
    autoencoder_model = AutoencoderModel.load(_require(MODELS_DIR / filenames["autoencoder"], data))

    # Point the SHAP explainer at the same XGBoost model that just scored the transaction.
    shap_reasons.MODEL_PATH = xgb_path
    shap_reasons.load_explainer.cache_clear()

    return {
        "xgb": XGBAdapter(xgb_model),
        "iforest": iforest_model,
        "autoencoder": autoencoder_model,
    }


def explain(features, model_scores):
    from ..explain.shap_reasons import explain as shap_explain

    return shap_explain(features, model_scores)
