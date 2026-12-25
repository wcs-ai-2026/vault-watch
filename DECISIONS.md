# Live pipeline decisions

| Setting | Initial choice | Rationale |
| --- | --- | --- |
| Ensemble | Arithmetic mean of XGBoost, Isolation Forest, and autoencoder scores | Equal weighting while the three integrations are being developed. |
| Alert threshold | Flag scores strictly above 0.75 | Placeholder for exercising the flagged path with stubs. Select the final threshold on validation data and record precision and recall here. Targets are at least 80% precision and 85% recall. |
| Replay rate | 10 transactions per second by default | Matches the demo throughput target and can be changed with `--rate`. |


## VW-38 Autoencoder scoring
Use `score = e / (e + m)`, where `e` is reconstruction error and `m` is the median reconstruction error on the normal training sample. An error equal to `m` scores 0.5. The signed-log balance transform and percentile clipping reduced average precision in our validation experiments, so v1 keeps the existing preprocessing and score mapping. See the VW-38 PR for results. Evaluate score scaling, weights, and the alert threshold together on shared validation rows during ensemble tuning.