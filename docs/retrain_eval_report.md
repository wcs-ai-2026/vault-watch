# VW-25: Full Retraining and Evaluation Report

Owner: Rund

Validation date: January 2, 2027

Status: Successful full-scale execution

## Objective

Provide one command that rebuilds the dataset features, retrains all
four models, tunes the ensemble and evaluates the locked test set.

Command:

    python scripts/retrain_and_eval.py

## Dataset

Full PaySim dataset: 6,362,620 transactions.

| Split | Steps | Transactions | Fraud cases |
|---|---|---:|---:|
| Train | 1-323 | 4,463,587 | 3,643 |
| Validation | 324-378 | 980,416 | 564 |
| Test | 379-743 | 918,617 | 4,006 |

All models use the frozen VW-24 schema of 29 numerical features.
Transaction IDs are retained for alignment but excluded from model inputs.

Account-history features use strictly earlier transaction steps.
History is carried across chronological split boundaries.

No missing or infinite feature values were found.

## Implementation

- Added engineered-feature support to Logistic Regression and XGBoost
  while retaining their existing raw-feature interfaces.
- Added a shared full-dataset training module.
- Enforced the frozen feature schema and transaction ID alignment.
- Trained models sequentially to reduce memory pressure.
- Verified saved checkpoints against predictions before serialization.
- Reused VW-48 ensemble weight and threshold selection functions.
- Preserved full numerical threshold precision.
- Added fail-fast pipeline orchestration and execution reports.
- Isolated generated artifacts in timestamped, Git-ignored directories.

## Training methodology

Logistic Regression and XGBoost are supervised models trained using
the training split and its fraud labels.

Isolation Forest is fitted on normal training transactions.

The Autoencoder is trained on a reproducible sample of 100,000
normal training transactions.

All models receive the same frozen feature schema.

Thresholds and ensemble weights are selected using validation only.
The selected configuration is frozen before test scoring.

The existing XGBoost hyperparameters are retained as a starting point;
they have not been independently retuned for the new feature schema.

## Validation results

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Baseline | 0.8008 | 0.3635 | 0.5000 | 0.5628 |
| XGBoost | 0.8009 | 0.8989 | 0.8471 | 0.9549 |
| Isolation Forest | 0.0046 | 0.6241 | 0.0091 | 0.0062 |
| Autoencoder | 0.0012 | 0.9628 | 0.0024 | 0.0218 |
| Ensemble | 0.8006 | 0.9043 | 0.8493 | 0.8989 |

PR-AUC is reported using average precision.

Isolation Forest and Autoencoder could not satisfy the 80% validation
precision constraint individually. Both use an explicitly recorded
fallback threshold of 0.5.

## Frozen ensemble configuration

| Model | Weight |
|---|---:|
| XGBoost | 0.65 |
| Isolation Forest | 0.05 |
| Autoencoder | 0.30 |

Ensemble threshold: 0.3447154078348247

A transaction is flagged when its weighted ensemble score is strictly
greater than the threshold.

The ensemble achieved 80.06% precision and 90.43% recall on validation.

## Locked-test results

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9881 | 0.4136 | 0.5831 | 0.8307 | 0.997533 |
| XGBoost | 0.9582 | 0.9154 | 0.9363 | 0.9912 | 0.999959 |
| Isolation Forest | 0.0402 | 0.6757 | 0.0758 | 0.1038 | 0.899553 |
| Autoencoder | 0.0082 | 0.9651 | 0.0162 | 0.1686 | 0.928333 |
| Ensemble | 0.9617 | 0.9161 | 0.9384 | 0.9297 | 0.984735 |

### Confusion matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Baseline | 914591 | 20 | 2349 | 1657 |
| XGBoost | 914451 | 160 | 339 | 3667 |
| Isolation Forest | 849926 | 64685 | 1299 | 2707 |
| Autoencoder | 446079 | 468532 | 140 | 3866 |
| Ensemble | 914465 | 146 | 336 | 3670 |

Both XGBoost and the ensemble exceed the project targets of
80% precision and 85% recall.

The ensemble detects three additional fraud cases and produces
14 fewer false positives than XGBoost at their respective
validation-selected thresholds.

XGBoost retains better overall ranking performance based on PR-AUC.

## Execution performance

Environment: MacBook Air, 16 GB RAM, Python 3.11.

| Stage | Seconds |
|---|---:|
| Chronological split generation | 4.32 |
| Feature generation | 53.83 |
| Model training and validation scoring | 80.73 |
| Ensemble tuning and evaluation | 52.19 |
| Total | 191.07 |

Total execution time: approximately 3.18 minutes.

Generated run artifacts: approximately 323 MB.

All four stages completed successfully.

Peak memory consumption was not measured.

## Automated testing

Final regression suite: 114 tests passed.

Coverage includes:

- Frozen feature schema validation.
- Transaction ID and label alignment.
- Duplicate and missing transaction ID rejection.
- Invalid prediction rejection.
- Engineered-feature model training.
- Model serialization compatibility.
- Evaluation metrics and confusion matrices.
- Strict threshold semantics.
- Validation threshold selection.
- Frozen evaluation configuration.
- Pipeline execution order.
- Dry-run behaviour.
- Failure handling.
- Independent run directories.

## Limitations

- PaySim contains strong simulator-specific balance-related fraud
  patterns, as documented in VW-23.
- High PaySim performance does not establish real-world generalization.
- Novel fraud scenario performance has not been evaluated here.
- XGBoost hyperparameters have not been retuned for the frozen schema.
- Individual anomaly models do not meet the precision target.
- The newly trained artifacts have not been deployed to the live pipeline.
- Stateful account-history integration during live scoring remains
  a separate integration requirement.
- Offline execution time does not establish live scoring latency.
- Full-scale execution has been verified on a 16 GB machine;
  performance on lower-memory systems remains unverified.

## Conclusion

VW-25 satisfies its functional acceptance criteria.

One command successfully rebuilds the chronological splits and frozen
features, retrains all four models, tunes the ensemble on validation
and evaluates the locked test dataset.

The ensemble achieves 96.17% precision and 91.61% recall on the
locked PaySim test set.
