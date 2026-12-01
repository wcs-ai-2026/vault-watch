# VaultWatch handoff formats

1. **Transaction**. A raw PaySim row plus a stable string `txn_id`. Supply `step`, `type`, `amount`, `nameOrig`, `nameDest`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, and `newbalanceDest`. Optional `isFraud` and `scenario` fields are evaluation metadata.
2. **Features**. `make_features(txns: pd.DataFrame) -> pd.DataFrame` takes transactions in step order and returns one row per transaction. See [FEATURES.md](FEATURES.md). The full feature splits are stored as `data/processed/features_{train,val,test}.parquet`.
3. **Model**. Each model supports `fit(X, y=None)`, `predict_score(X)`, `save(path)`, and class method `load(path)`. `predict_score` returns one number from 0 to 1 per row, with larger values indicating greater risk. Split predictions use `predictions/<model>_<split>.csv` with columns `txn_id,score`.
4. **Explanation**. `explain(features, model_scores)` takes two dictionaries and returns a dictionary with `reasons` (up to three, each containing `feature`, `value`, `impact`, and `text`) and a `sentence`.
5. **Alert**. `score_transaction(txn)` returns the record below. The replay appends one record per scored transaction to `data/live/alerts.jsonl`. Unflagged records have an empty reason list and sentence. Unknown evaluation metadata is `null`. Latency covers scoring and explanation in milliseconds.

```json
{
  "txn_id": "T0004821",
  "step": 612,
  "type": "TRANSFER",
  "amount": 181000.0,
  "risk_score": 0.92,
  "model_scores": {"xgb": 0.96, "iforest": 0.91, "autoencoder": 0.87},
  "flagged": true,
  "reasons": [
    {"feature": "balance_drained", "value": 1, "impact": 0.41, "text": "Sender's balance went to zero"}
  ],
  "sentence": "Flagged because the transfer drained the sender's balance.",
  "is_fraud": 1,
  "scenario": null,
  "latency_ms": 340
}
```
