# VaultWatch Feature Dictionary


**Status: FINAL — VW-24**

**Schema version: 1.0**

**Owner: Rund**

The VaultWatch feature schema is frozen at 29 numerical
predictors and one transaction identifier.

The final schema incorporates the original transaction
features (VW-19), full feature pipeline (VW-21),
account-history features (VW-22), and leakage review (VW-23).

Earlier sections document historical versions of the pipeline.
The final schema defined in VW-24 takes precedence.

Any future changes to feature names, definitions, column
ordering, or feature count require a reviewed pull request.

Full-scale dataset regeneration remains pending under VW-22.
The schema freeze does not certify existing parquet files
or trained model artifacts as compatible with version 1.0.


## Version 0 — VW-19

The initial feature pipeline transforms raw PaySim transactions into 21 numerical features and one transaction identifier. Features are generated using `make_features()` in `src/vaultwatch/features/features.py`.

## Transaction Amount Features

| Feature | Description |
|---|---|
| `amount` | Original transaction amount. |
| `log_amount` | Natural logarithm of 1 + amount, reducing the effect of large transaction values. |
| `amount_to_balance_ratio` | Transaction amount divided by the initial origin balance. Defaults to zero when the denominator is zero. |

## Balance Features

| Feature | Description |
|---|---|
| `oldbalanceOrg` | Origin account balance before the transaction. |
| `newbalanceOrig` | Origin account balance after the transaction. |
| `oldbalanceDest` | Destination account balance before the transaction. |
| `newbalanceDest` | Destination account balance after the transaction. |
| `orig_balance_change` | New origin balance minus old origin balance. |
| `dest_balance_change` | New destination balance minus old destination balance. |
| `balance_drained` | Binary indicator equal to 1 when a positive origin balance becomes zero. |
| `orig_balance_depletion_ratio` | Proportion of the initial origin balance removed. Negative values indicate an increase in balance. Defaults to zero when the initial balance is zero. |
| `orig_balance_zero` | Binary indicator for an initial origin balance of zero. |
| `dest_balance_available` | Binary indicator based on whether the destination is a non-merchant account. Merchant balance information is unavailable in PaySim. |

## Temporal Features

| Feature | Description |
|---|---|
| `hour_of_day` | Simulated hour calculated as step modulo 24. |
| `hour_sin` | Sine transformation of the simulated hour. |
| `hour_cos` | Cosine transformation of the simulated hour. |

Cyclical encoding preserves the proximity between hours at the beginning and end of a daily cycle.

## Transaction Type Features

| Feature | Description |
|---|---|
| `type_CASH_IN` | Binary indicator for cash-in transactions. |
| `type_CASH_OUT` | Binary indicator for cash-out transactions. |
| `type_DEBIT` | Binary indicator for debit transactions. |
| `type_PAYMENT` | Binary indicator for payments. |
| `type_TRANSFER` | Binary indicator for transfers. |

All five columns are generated consistently, even when a transaction category is absent from the input.

## Transaction Identifier

`txn_id` is used to align transactions across feature datasets, model predictions and evaluation results. It must not be included as a model predictor.

Existing transaction IDs are preserved. For the original seed dataset, IDs follow the `seed-000000` convention using the original row index. Full datasets and live transactions should supply stable transaction IDs.

## Data Leakage Prevention

- `isFraud` is excluded from the feature dataset and used separately as the target label.
- `isFlaggedFraud` is excluded because it contains information from PaySim's existing fraud detection rules.
- Raw account identifiers are excluded from model inputs.
- Chronological split boundaries established in VW-18 remain unchanged.
- Post-transaction balances are included because VaultWatch monitors completed transactions.
- Balance-derived features require further review for simulator-specific artifacts and potential leakage.

## Generated Dataset

- Input: `data/seed/paysim_sample.parquet`
- Output: `data/seed/paysim_features.parquet`
- Transactions: 200,000
- Numerical features: 21
- Total columns: 22
- Missing values: 0
- Infinite values: 0

## Testing

The feature pipeline is tested using `tests/test_features.py`. Tests cover feature dimensions, balance calculations, safe division, transaction type encoding, temporal features, transaction identifiers and exclusion of prohibited columns.

## Full Feature Pipeline (VW-21)

### Shared feature interface

```python
from vaultwatch.features import make_features
```

`make_features(txns: pd.DataFrame) -> pd.DataFrame`

- Accepts a DataFrame of PaySim transactions sorted by step.
- Preserves transaction IDs and row ordering.
- Returns one row per transaction with 21 numerical features and `txn_id`.
- Does not require fraud labels.
- Produces consistent feature columns across training, validation and testing.

### Reproducing the full feature datasets

Run the following commands from the repository root:

```bash
python src/vaultwatch/data/split.py
PYTHONPATH=src python -m vaultwatch.features.build_features
```

The first command is only necessary if the chronological splits have not already been generated.

### Generated datasets

| File | Rows | Columns |
|---|---:|---:|
| `data/processed/features_train.parquet` | 4,463,587 | 22 |
| `data/processed/features_val.parquet` | 980,416 | 22 |
| `data/processed/features_test.parquet` | 918,617 | 22 |

All three datasets have been validated for transaction alignment, unique transaction IDs, consistent feature columns, missing values and infinite values.

### Model integration

Features must be joined with ground-truth labels using `txn_id`.

```python
import pandas as pd

features = pd.read_parquet(
    "data/processed/features_train.parquet"
)

txns = pd.read_parquet(
    "data/processed/train.parquet"
)

dataset = features.merge(
    txns[["txn_id", "isFraud"]],
    on="txn_id",
    validate="one_to_one"
)

X_train = dataset.drop(columns=["txn_id", "isFraud"])
y_train = dataset["isFraud"]
```

The transaction identifier must not be used as a model predictor. The same feature definitions and column ordering must be used during training and inference.

## Account-History Features (VW-22)

Account-history features capture historical sender and receiver
behaviour using transactions from strictly earlier PaySim steps.

| Feature | Description | Default |
|---|---|---|
| `sender_avg_amount` | Mean amount of previous outgoing transactions | 0 |
| `amount_vs_sender_avg` | Current amount divided by historical sender average | 0 |
| `sender_txns_last_24h` | Number of outgoing transactions in the previous 24 hours | 0 |
| `sender_has_history` | Whether the sender has previous outgoing transactions | 0 |
| `dest_is_new` | Whether the sender has never previously transacted with the receiver | 1 |
| `receiver_avg_amount` | Mean amount of previous incoming transactions | 0 |
| `receiver_txns_last_24h` | Number of incoming transactions in the previous 24 hours | 0 |
| `receiver_has_history` | Whether the receiver has previous incoming transactions | 0 |

### Temporal Leakage Prevention

- Only transactions from strictly earlier steps contribute
  to historical features.
- Transactions within the same hour do not contribute to
  each other's history.
- The rolling 24-hour window includes step t-24 and
  excludes step t.
- Fraud labels are never used in historical calculations.
- Validation receives training history.
- Testing receives training and validation history.
- Historical averages of zero produce a ratio of zero
  to prevent division by zero.

### PaySim Training Data Findings

Analysis of the 4,463,587 training transactions revealed:

- 4,458,949 unique senders.
- 4,633 senders appeared more than once.
- Only 4,601 transactions had strictly earlier sender history.
- 2,512,631 transactions had strictly earlier receiver history.
- No repeated sender-receiver pairs were observed.

Sender-history features are therefore sparse in PaySim.
They are retained to support behavioural anomaly detection
and synthetic fraud scenarios.

Receiver-history features were added because receivers
exhibit substantially more repeated activity.

Observed training fraud rates:

| Account history | Without history | With history |
|---|---:|---:|
| Sender | 0.081588% | 0.108672% |
| Receiver | 0.118301% | 0.053132% |

These associations do not establish predictive improvement.
Model performance must be evaluated on validation data.

### Updated Feature Interface

    make_features(txns, history=None)

The optional history argument accepts previous transactions
containing nameOrig, nameDest, step and amount.

The updated feature schema contains 29 numerical features
and one transaction ID.

### Testing

33 unit tests passed, including tests for:

- Historical averages and transaction counts
- Same-hour leakage prevention
- Future transaction independence
- History across chronological splits
- Exact 24-hour window boundaries
- Missing and infinite values
- Fraud label independence
- Transaction index preservation

### Integration Notes and Limitations

- Existing trained models may require retraining or
  explicit feature-column selection.
- Live scoring must supply historical transactions
  explicitly. History is not stored globally.
- Existing VW-21 feature parquet files retain the old schema.
- Full dataset regeneration and memory benchmarking
  remain pending due to local hardware constraints.
- The existing seed feature artifact has not been regenerated.


## Final Feature Schema (VW-24)

Status: FINAL
Schema version: 1.0

The following columns must be generated in this exact order.

| Position | Column | Role |
|---:|---|---|
| 1 | txn_id | Metadata |
| 2 | amount | Predictor |
| 3 | log_amount | Predictor |
| 4 | oldbalanceOrg | Predictor |
| 5 | newbalanceOrig | Predictor |
| 6 | oldbalanceDest | Predictor |
| 7 | newbalanceDest | Predictor |
| 8 | orig_balance_change | Predictor |
| 9 | dest_balance_change | Predictor |
| 10 | balance_drained | Predictor |
| 11 | orig_balance_depletion_ratio | Predictor |
| 12 | amount_to_balance_ratio | Predictor |
| 13 | orig_balance_zero | Predictor |
| 14 | dest_balance_available | Predictor |
| 15 | hour_of_day | Predictor |
| 16 | hour_sin | Predictor |
| 17 | hour_cos | Predictor |
| 18 | type_CASH_IN | Predictor |
| 19 | type_CASH_OUT | Predictor |
| 20 | type_DEBIT | Predictor |
| 21 | type_PAYMENT | Predictor |
| 22 | type_TRANSFER | Predictor |
| 23 | sender_avg_amount | Predictor |
| 24 | amount_vs_sender_avg | Predictor |
| 25 | sender_txns_last_24h | Predictor |
| 26 | sender_has_history | Predictor |
| 27 | dest_is_new | Predictor |
| 28 | receiver_avg_amount | Predictor |
| 29 | receiver_txns_last_24h | Predictor |
| 30 | receiver_has_history | Predictor |

### Schema Requirements

- Exactly 30 output columns.
- Exactly 29 numerical predictors.
- One stable transaction identifier.
- No missing or infinite predictor values.
- Consistent column names and ordering across splits.
- One feature row per input transaction.
- No fraud labels, fraud flags, raw account identifiers
  or scenario metadata as predictors.
- Historical features must use strictly earlier steps.
- Training and inference must use consistent feature
  definitions and historical context.

### Expected Full Dataset Schema

| Dataset | Expected rows | Expected columns |
|---|---:|---:|
| features_train.parquet | 4,463,587 | 30 |
| features_val.parquet | 980,416 | 30 |
| features_test.parquet | 918,617 | 30 |

These are expected dimensions following regeneration.
Existing VW-21 artifacts contain 22 columns and must
not be treated as version 1.0 feature datasets.

### Leakage Review

All 29 numerical predictors were reviewed in VW-23.
See LEAKAGE_REVIEW.md for the complete assessment.

No additional features were removed because no
conventional leakage was confirmed under the current
completed-transaction scoring contract.

PaySim-specific simulation shortcuts remain a known
limitation. A restricted-feature ablation study is
recommended to assess model generalization.

### Feature Change Policy

The feature schema is frozen following VW-24.

Any proposed change to feature names, definitions,
ordering, additions or removals must be submitted
through a reviewed pull request.

Each schema-changing pull request must:

1. Explain the reason for the change.
2. Update FEATURES.md and the schema version.
3. Update affected regression tests.
4. Review potential data leakage.
5. Assess compatibility with existing models.
6. Regenerate affected feature datasets.
7. Retrain or update affected model artifacts.
8. Communicate the change to model and streaming owners.

Experimental feature subsets may be evaluated separately
without modifying the canonical feature schema.

### Model Integration

All models using the shared feature pipeline must
validate their expected predictor names and ordering.

Transaction IDs are metadata and must not be passed
to models as predictors.

Existing seed-based models and previously trained
model artifacts must be migrated or explicitly adapted
before integration with the final feature schema.

### Outstanding Validation

- Full-scale feature regeneration under VW-22.
- Memory and runtime benchmarking.
- Model migration and retraining.
- Stateful historical feature integration in live scoring.

These outstanding items do not change the frozen
feature definitions.
