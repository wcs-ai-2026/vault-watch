# vault-watch
### Manual Download

1. Visit the [PaySim dataset on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1).
2. Sign in to your Kaggle account (or create one if needed).
3. Click **Download** to download the dataset as a ZIP file.
4. Extract the ZIP file to obtain the CSV file:
   `PS_20174392719_1491204439457_log.csv`
5. In the root directory of the cloned VaultWatch repository, create the following folders if they do not already exist:

   ```bash
   mkdir -p data/raw
   ```

6. Move the extracted CSV file into `data/raw/`.

   Your project structure should look like:

   ```text
   vault-watch/
   ├── README.md
   └── data/
       └── raw/
           └── PS_20174392719_1491204439457_log.csv
   ```

7. Verify that the file is in the correct location:

   ```bash
   ls -lh data/raw/
   ```

**Important:** The full PaySim dataset must remain local and should never be committed to GitHub. Ensure `data/raw/` is included in `.gitignore`.

### Live replay

First, train the three models on the seed sample and save them to `models_saved/`:

```bash
PYTHONPATH=src python -m vaultwatch.ensemble.train
```

Pass `--data full` to train on the full processed PaySim splits (`data/processed/`) instead of the seed sample, saving to `models_saved/xgb.joblib`, `iforest.joblib`, and `autoencoder.pt`.

On macOS, XGBoost needs `libomp`. If training or replay fails to import XGBoost, run `brew install libomp`.

After training, choose the ensemble weights and alert threshold on validation data:

```bash
PYTHONPATH=src python -m vaultwatch.ensemble.tune
```

Pass `--data full` to tune on the full validation split instead of the seed sample. This writes `src/vaultwatch/ensemble/config.json` (used by the live pipeline) and `docs/ensemble_report.md` (a comparison against the old placeholder average/threshold).

From the repository root, with pandas, NumPy, and PyArrow installed:

```bash
PYTHONPATH=src python -m vaultwatch.stream.replay --limit 100
```

Replay uses the processed test split when available and otherwise uses the test-period rows of the checked-in seed sample. It appends to `data/live/alerts.jsonl` at 10 transactions per second by default. Use `--input`, `--output`, and `--rate` to override those defaults. Scores and explanations now come from the real trained models, using the seed models and tuned seed weights/threshold by default. Pass `--models full` to use the full-data models and settings instead. Pass `--stubs` to use the old placeholder scores instead (no training required).

## Full Retraining and Evaluation (VW-25)

Run from the repository root with the Python environment activated
and the full PaySim CSV available in data/raw/.

    python scripts/retrain_and_eval.py

This command automatically:

1. Rebuilds the chronological train, validation and test splits.
2. Generates the frozen VW-24 feature schema (29 model features).
3. Retrains Logistic Regression, XGBoost, Isolation Forest and Autoencoder.
4. Saves and verifies model checkpoints.
5. Generates validation predictions.
6. Selects model thresholds and ensemble weights using validation only.
7. Evaluates the frozen configuration on the locked test split.
8. Saves predictions, evaluation metrics and execution timings.

### Optional commands

Preview the pipeline without executing it:

    python scripts/retrain_and_eval.py --dry-run

Reuse existing chronological splits:

    python scripts/retrain_and_eval.py --skip-split

Reuse existing splits and engineered features:

    python scripts/retrain_and_eval.py --skip-split --skip-features

### Generated artifacts

Each execution creates a separate timestamped directory under
data/processed/retrain/ containing:

- models/
- predictions/
- evaluation_config.json
- evaluation_report.json
- evaluation_summary.csv
- pipeline_report.json

Generated artifacts are excluded from Git. Existing live model
checkpoints and ensemble configurations are not overwritten.

The pipeline stops immediately if a stage fails. Test data is not
used for fitting models or selecting thresholds and weights.

See docs/retrain_eval_report.md for the full-scale validation results,
performance metrics and remaining limitations.
