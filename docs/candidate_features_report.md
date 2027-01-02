# VW-26: Candidate Feature Exploration

Owner: Rund

Date: January 2, 2027

Status: Completed

## Objective

Explore at least three candidate features on the PaySim seed
sample and document their predictive usefulness, redundancy,
potential leakage risks and live-scoring feasibility.

Five candidate features were implemented and evaluated without
modifying the frozen VW-24 feature schema.

## Dataset and methodology

The PaySim seed contains 200,000 transactions and 258 fraud cases.

| Split | Steps | Transactions | Fraud cases |
|---|---|---:|---:|
| Train | 1-323 | 139896 | 115 |
| Validation | 324-378 | 30867 | 11 |
| Test | 379-743 | 29237 | 132 |

The test portion was excluded from candidate selection.

Baseline features were regenerated using the frozen 29-feature
schema. Validation account-history features received training
history.

Candidate reference statistics were fitted on training data only.

Seven XGBoost experiments were conducted:

- Frozen 29-feature baseline.
- Baseline plus each of the five candidates individually.
- Baseline plus all five candidates.

All experiments used identical hyperparameters and random seed 42.

Average precision (PR-AUC) was the primary comparison metric.
ROC-AUC was recorded as a secondary metric.

## Candidate definitions

### 1. Amount relative to transaction type median

Feature: amount_vs_type_median

Current transaction amount divided by the training median amount
for its transaction type.

Unseen transaction types use the global training median.

Hypothesis: contextualizing transaction amounts by category
helps identify unusual spending or transfer behaviour.

### 2. Sender balance error

Feature: sender_balance_error

Absolute difference between the observed sender balance change
and the expected balance change based on transaction amount
and direction.

CASH_IN expects a positive sender balance change.
Other transaction types expect a negative change.

Hypothesis: unexpected balance movements may indicate anomalies.

### 3. Receiver balance error

Feature: receiver_balance_error

Absolute difference between observed and expected receiver
balance changes.

CASH_IN expects a negative receiver balance change.
Other transaction types expect a positive change.

Merchant destinations receive a default value of zero because
their balance information is unavailable.

Hypothesis: inconsistent destination balance movements may
indicate anomalous transactions.

### 4. Round amount indicator

Feature: round_amount_1000

Binary indicator for positive transaction amounts divisible
by 1000 monetary units, calculated using integer cents.

Hypothesis: unusually round amounts may indicate structured
or automated transactions.

### 5. Amount percentile by transaction type

Feature: amount_type_percentile

Empirical percentile of the current transaction amount relative
to the training amount distribution for its transaction type.

Unseen types use the global training distribution.

Hypothesis: transaction amount rankings provide a normalized
measure of unusual transaction size.

## Experimental results

| Experiment | Predictors | PR-AUC | ROC-AUC | Delta PR-AUC (pp) |
|---|---:|---:|---:|---:|
| Baseline | 29 | 0.972255 | 0.999988 | 0.000000 |
| Amount vs type median | 30 | 0.977750 | 0.999991 | +0.549451 |
| Sender balance error | 30 | 1.000000 | 1.000000 | +2.774498 |
| Receiver balance error | 30 | 0.984160 | 0.999994 | +1.190476 |
| Round amount | 30 | 0.961772 | 0.999985 | -1.048346 |
| Amount type percentile | 30 | 0.977750 | 0.999991 | +0.549451 |
| All candidates | 34 | 1.000000 | 1.000000 | +2.774498 |

Four of the five individual candidates improved validation
average precision.

All candidate features contained zero missing and infinite values.

## Redundancy analysis

| Candidate | Closest existing feature | Absolute Pearson correlation |
|---|---|---:|
| Amount vs type median | amount | 0.765408 |
| Sender balance error | amount | 0.986687 |
| Receiver balance error | dest_balance_change | 0.443618 |
| Round amount | dest_balance_change | 0.441357 |
| Amount type percentile | log_amount | 0.531094 |

Pearson correlation measures linear association and does not
establish complete feature independence or redundancy.

Both amount normalization candidates are deterministic
transformations of transaction amount and type. They produced
identical validation performance in this experiment.

## Findings and recommendations

### Amount vs type median

Produced a modest improvement in average precision.

The feature is interpretable and requires only stored
training reference medians during live scoring.

Recommendation: retain as an experimental candidate.

### Sender balance error

Achieved perfect validation average precision and ROC-AUC.

All validation fraud cases had zero sender balance error,
whereas legitimate transactions had a mean error of 158300.56.

The feature is also highly correlated with transaction amount.

These results reinforce the simulator-specific balance
concerns documented in VW-23.

Perfect validation performance does not establish leakage
or real-world generalization.

Recommendation: do not promote to the frozen schema.
Investigate simulator dependence and novel fraud scenarios.

### Receiver balance error

Improved average precision by approximately 1.19 percentage
points.

Fraudulent transactions had substantially larger average
receiver balance discrepancies than legitimate transactions.

The feature depends on reliable post-transaction balances
and may exploit simulator-specific inconsistencies.

Recommendation: investigate further before adoption.

### Round amount indicator

Reduced average precision by approximately 1.05 percentage
points.

Approximately 99.91% of validation transactions had a
feature value of zero. No validation fraud cases triggered
the indicator.

Recommendation: do not add to the current feature schema.

### Amount type percentile

Improved average precision by approximately 0.55 percentage
points.

Provides a bounded and interpretable measure of transaction
size relative to its category.

Live scoring would require persisted training reference
distributions or an equivalent quantile representation.

Recommendation: prioritize for further validation alongside
the median-based alternative.

## Leakage and live-scoring considerations

- No candidate uses fraud labels or isFlaggedFraud as inputs.
- Amount reference statistics are fitted on training only.
- No validation or test transactions contribute to reference fitting.
- Balance discrepancy features require post-transaction balances,
  consistent with the completed-transaction scoring contract.
- Balance discrepancy features may amplify PaySim artifacts.
- Expected balance changes are simplified experimental assumptions
  and require validation against real transaction semantics.
- Missing merchant receiver balances are represented by zero
  discrepancy and distinguished by the existing availability feature.
- Round amount calculations use integer cents.
- No candidate requires additional account-history state.
- Live scoring latency was not benchmarked.

## Limitations

- The validation split contains only 11 fraud cases.
- Small changes in fraud ranking can substantially affect PR-AUC.
- Results are based on a single model configuration and random seed.
- Feature subsampling can affect results when predictors are added.
- The seed sample contains incomplete account histories.
- The baseline already achieves very high validation performance.
- Candidate selection on validation can introduce selection bias.
- No held-out test evaluation was performed for this experiment.
- No full-dataset or novel-scenario validation was performed.
- These findings do not establish real-world generalization.

## Reproduction

Run from the repository root:

    OMP_NUM_THREADS=1 PYTHONPATH=src python scripts/experiment_candidate_features.py

Generated reports:

- docs/candidate_features_results.csv
- docs/candidate_features_profiles.csv

## Conclusion

VW-26 satisfies its acceptance criteria of testing and documenting
at least three candidate feature ideas.

Five candidates were evaluated across seven model experiments.

Amount type percentile and amount relative to type median are
recommended for further experimentation.

Balance discrepancy features require additional investigation
because of their potential dependence on PaySim simulation artifacts.

The round amount indicator is not recommended for adoption based
on the current evidence.

No changes are proposed to the frozen VW-24 production schema.
