
# VW-23: Feature Leakage Review

Owner: Rund

## 1. Objective

Review every VaultWatch feature for potential data leakage,
including direct target leakage, temporal leakage, proxy
leakage and prediction-time availability.

The review also investigates PaySim-specific simulation
shortcuts that may inflate model performance.

## 2. Feature-by-Feature Review

| Feature | Assessment | Reason |
|---|---|---|
| amount | Retain | Available in the transaction record. |
| log_amount | Retain | Deterministic transformation of amount. |
| oldbalanceOrg | Retain with caution | Available before the transaction but contributes to a PaySim simulation shortcut. |
| newbalanceOrig | Retain with caution | Supplied by the scoring contract. Requires post-transaction balance availability. |
| oldbalanceDest | Retain | Supplied by the scoring contract. |
| newbalanceDest | Retain with caution | Requires post-transaction balance availability. |
| orig_balance_change | Retain with caution | Derived from sender balances. May encode simulator-specific behaviour. |
| dest_balance_change | Retain with caution | Derived from receiver balances supplied at scoring time. |
| balance_drained | Retain with caution | Legitimate fraud indicator but strongly associated with PaySim's fraud-generation behaviour. |
| orig_balance_depletion_ratio | Retain with caution | Derived from sender balances. Potential simulation shortcut. |
| amount_to_balance_ratio | Retain with caution | Near-perfect fraud shortcut identified in training data. |
| orig_balance_zero | Retain | Uses the sender's original balance. |
| dest_balance_available | Retain | Derived from the receiver account prefix. May encode simulator-specific account conventions. |
| hour_of_day | Retain | Derived from the current transaction step. |
| hour_sin | Retain | Deterministic transformation of hour_of_day. |
| hour_cos | Retain | Deterministic transformation of hour_of_day. |
| type_CASH_IN | Retain | Transaction type is available at scoring time. |
| type_CASH_OUT | Retain | Transaction type is available at scoring time. |
| type_DEBIT | Retain | Transaction type is available at scoring time. |
| type_PAYMENT | Retain | Transaction type is available at scoring time. |
| type_TRANSFER | Retain | Transaction type is available at scoring time. |
| sender_avg_amount | Retain | Uses strictly earlier outgoing transactions. |
| amount_vs_sender_avg | Retain | Uses current amount and strictly earlier sender history. |
| sender_txns_last_24h | Retain | Excludes current and future steps. |
| sender_has_history | Retain | Indicates strictly earlier sender activity. |
| dest_is_new | Retain | Checks sender-receiver relationships from earlier steps only. |
| receiver_avg_amount | Retain | Uses strictly earlier incoming transactions. |
| receiver_txns_last_24h | Retain | Excludes current and future steps. |
| receiver_has_history | Retain | Indicates strictly earlier receiver activity. |

All 29 numerical features were reviewed.

Post-transaction balance features are permitted under the
current transaction contract. They must be reconsidered
if VaultWatch moves to pre-execution fraud detection.

## 3. Excluded Columns

| Column | Reason |
|---|---|
| isFraud | Ground-truth target label. Direct target leakage if used as a predictor. |
| isFlaggedFraud | Existing PaySim fraud flag. Potential proxy leakage. |
| txn_id | Transaction identifier. Retained only for joining and tracking predictions. |
| nameOrig | Raw sender identifier. Used only for feature engineering. |
| nameDest | Raw receiver identifier. Used only for feature engineering. |
| scenario | Evaluation metadata. Must not be used as a predictor. |
| is_fraud | Evaluation metadata. Must not be used as a predictor. |

isFlaggedFraud is removed during dataset splitting.

Fraud labels are retained separately for supervised
training and evaluation, not as model inputs.

## 4. Temporal Leakage Prevention

The dataset uses the chronological VW-18 split:

- Training: steps 1-323
- Validation: steps 324-378
- Testing: steps 379-743

Historical features use only transactions from steps
strictly earlier than the current transaction.

Transactions within the same step cannot contribute
to each other's history.

The rolling 24-hour window is [t-24, t).

Validation transactions receive training history.
Test transactions receive training and validation history.

Earlier transactions within each split may contribute
to later transactions in that split.

Fraud labels are not included in historical calculations.

VW-22 unit tests verify future transaction independence,
same-hour leakage prevention and cross-split consistency.

## 5. Empirical Training Data Investigation

All empirical investigations were conducted exclusively
on the training split.

Training dataset:

- Total transactions: 4,463,587
- Legitimate transactions: 4,459,944
- Fraudulent transactions: 3,643

### Feature Associations

| Condition | Legitimate (%) | Fraudulent (%) |
|---|---:|---:|
| Amount equals original sender balance | 0.0000 | 97.9962 |
| Sender balance drained | 23.5184 | 97.9413 |
| Sender original balance is zero | 33.2140 | 0.7686 |
| Sender new balance is zero | 56.5144 | 98.7099 |
| Receiver balances both zero | 36.2657 | 49.0530 |
| Receiver balance unchanged | 36.2657 | 49.0804 |

### PaySim Simulation Shortcut

The following rule was investigated:

    amount == oldbalanceOrg

Training results:

- True positives: 3,570
- False positives: 0
- True negatives: 4,459,944
- False negatives: 73
- Precision: 100%
- Recall: 97.9962%
- F1: approximately 98.99%

Using an absolute tolerance of 0.01 produced only
one additional false positive.

The relationship also persists within transaction types:

| Transaction type | Legitimate matches (%) | Fraudulent matches (%) |
|---|---:|---:|
| CASH_OUT | 0.0000 | 98.6346 |
| TRANSFER | 0.0000 | 97.3510 |

This indicates a near-perfect simulation shortcut
in the training data.

The relationship may allow models to achieve high
performance without learning generalizable fraud behaviour.

However, amount and original sender balance are both
available at scoring time. Their relationship is not
confirmed conventional target leakage.

### Transaction Type Bias

All observed training fraud belongs to CASH_OUT
or TRANSFER transactions.

Transaction type is a legitimate predictor, but this
distribution may encourage models to overlook novel
fraud involving other transaction types.

## 6. Recommended Ablation Study

Evaluate models with the complete feature set and
a restricted feature set excluding:

- oldbalanceOrg
- newbalanceOrig
- orig_balance_change
- balance_drained
- orig_balance_depletion_ratio
- amount_to_balance_ratio
- orig_balance_zero

Removing only amount_to_balance_ratio is insufficient
because models can reconstruct similar relationships
from the original balance columns.

Compare precision, recall, F1 and average precision
on validation data.

Evaluate generalization using novel fraud scenarios.

The test split must remain locked during feature
selection and model tuning.

This ablation experiment has not yet been performed.

## 7. Model Pipeline Review

### Logistic Regression

- Explicit predictor selection excludes labels and IDs.
- StandardScaler and OneHotEncoder are fitted on
  training data through the sklearn pipeline.
- Validation and test rows are scored after training.
- Uses a fixed threshold of 0.5.
- No confirmed leakage in the inspected training script.

### XGBoost

- Explicit predictor selection excludes labels and IDs.
- Transaction type encoding uses predefined categories.
- Class weights are calculated from training labels.
- Validation and test rows are scored after training.
- Uses a fixed threshold of 0.5.
- No confirmed leakage in the inspected training script.

### Isolation Forest

- Loads the chronological training feature file.
- Aligns training labels using txn_id.
- Excludes txn_id from model inputs.
- Rejects feature files containing fraud labels or flags.
- Validation and test rows are scored after training.
- The underlying IsolationForestModel implementation
  was inspected.
- Fraud labels are used only to filter normal training rows.
- The forest is fitted exclusively on training data.
- No preprocessing is fitted on validation or test data.
- No confirmed leakage was identified.

### Autoencoder

- Selects legitimate training transactions using
  training labels.
- Fits StandardScaler exclusively on normal training rows.
- Calculates reconstruction-error reference from
  training rows.
- Excludes txn_id and fraud labels from predictors.
- Validation and test rows are scored after training.
- No confirmed leakage in the inspected implementation.

## 8. Integration Concerns

- Logistic regression and XGBoost currently use the
  seed dataset and raw transaction features.
- Isolation Forest and Autoencoder use the full
  engineered feature datasets.
- Prediction datasets and transaction IDs must be
  aligned before ensemble evaluation.
- All models may inherit PaySim simulation shortcuts.
- An explicit predictor allowlist is recommended for
  models that dynamically load feature columns.
- Live scoring must supply strictly earlier account
  history to reproduce offline historical features.
- Centralized threshold selection and ensemble tuning
  require a separate review.

## 9. Testing and Limitations

At the time of review, all 33 feature and history
unit tests passed.

Full VW-22 dataset regeneration remains pending due
to local hardware constraints.

No models were retrained during this leakage review.

The simulation shortcut findings are based on training
data only and do not establish performance on unseen
transactions or real-world banking data.

All 33 feature and history regression tests passed
following the leakage review (3.77 seconds).

## 10. Conclusion

All 29 numerical features have been reviewed.

Direct target labels and PaySim fraud flags are
already excluded from the shared feature pipeline.

No additional feature was confirmed to introduce
conventional target or temporal leakage under the
current scoring contract.

Therefore, no additional feature was removed.

A significant PaySim simulation shortcut was identified
in the relationship between transaction amount and
original sender balance.

A restricted-feature ablation study and novel fraud
scenario evaluation are recommended before drawing
conclusions about model generalization.
