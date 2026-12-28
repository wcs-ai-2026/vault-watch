# Ensemble weights and threshold report

Data: `full`. Rows used for tuning: 980,416 (564 fraud).

| Setup | Threshold | Precision | Recall | Frauds caught |
| --- | --- | --- | --- | --- |
| Old setup (average, threshold 0.75) | 0.7500 | 0.9897 | 0.6844 | 386 / 564 |
| Average, best threshold | 0.5593 | 0.8000 | 0.7801 | 440 / 564 |
| XGBoost alone, best threshold | 0.2526 | 0.8004 | 0.8103 | 457 / 564 |
| Chosen weights {'xgb': 0.55, 'iforest': 0.1, 'autoencoder': 0.35} | 0.4343 | 0.8010 | 0.8351 | 471 / 564 |

## Open question: "any one anomaly model is very sure" rule

An alert fires if Isolation Forest or the autoencoder scores above the 99.99th percentile of their own score among normal transactions in the tuning data, on top of the chosen weights and threshold.

- Extra alerts added: 196
- Extra frauds caught by those alerts: 0
