# Live pipeline decisions

| Setting | Initial choice | Rationale |
| --- | --- | --- |
| Ensemble | Arithmetic mean of XGBoost, Isolation Forest, and autoencoder scores | Equal weighting while the three integrations are being developed. |
| Alert threshold | Flag scores strictly above 0.75 | Placeholder for exercising the flagged path with stubs. Select the final threshold on validation data and record precision and recall here. Targets are at least 80% precision and 85% recall. |
| Replay rate | 10 transactions per second by default | Matches the demo throughput target and can be changed with `--rate`. |
