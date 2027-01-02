"""VW-26: Exploratory candidate feature evaluation on PaySim seed."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

from vaultwatch.features import make_features


SEED_PATH = Path("data/seed/paysim_sample.parquet")
OUTPUT_PATH = Path("docs/candidate_features_results.csv")
PROFILE_PATH = Path("docs/candidate_features_profiles.csv")

CANDIDATES = [
    "amount_vs_type_median",
    "sender_balance_error",
    "receiver_balance_error",
    "round_amount_1000",
    "amount_type_percentile",
]


class CandidateFeatures:
    """Fit candidate reference statistics on training data only."""

    def fit(self, train):
        self.type_medians = (
            train.groupby("type")["amount"].median().to_dict()
        )

        self.global_median = float(train["amount"].median())

        self.type_amounts = {
            name: np.sort(group["amount"].to_numpy())
            for name, group in train.groupby("type")
        }

        self.global_amounts = np.sort(
            train["amount"].to_numpy()
        )

        return self

    def transform(self, txns):
        result = pd.DataFrame(index=txns.index)

        amount = txns["amount"]

        medians = (
            txns["type"]
            .map(self.type_medians)
            .fillna(self.global_median)
        )

        result["amount_vs_type_median"] = (
            amount / medians.replace(0, np.nan)
        ).fillna(0)

        cash_in = txns["type"].eq("CASH_IN")

        expected_sender_change = np.where(
            cash_in, amount, -amount
        )

        expected_receiver_change = np.where(
            cash_in, -amount, amount
        )

        actual_sender_change = (
            txns["newbalanceOrig"] -
            txns["oldbalanceOrg"]
        )

        actual_receiver_change = (
            txns["newbalanceDest"] -
            txns["oldbalanceDest"]
        )

        result["sender_balance_error"] = np.abs(
            actual_sender_change -
            expected_sender_change
        )

        receiver_available = (
            ~txns["nameDest"].str.startswith("M")
        )

        result["receiver_balance_error"] = np.where(
            receiver_available,
            np.abs(
                actual_receiver_change -
                expected_receiver_change
            ),
            0.0,
        )

        # Convert monetary amounts to integer cents.
        cents = np.rint(amount.to_numpy() * 100).astype(
            np.int64
        )

        result["round_amount_1000"] = (
            (cents > 0) & (cents % 100000 == 0)
        ).astype(int)

        result["amount_type_percentile"] = 0.0

        for name, group in txns.groupby("type"):
            reference = self.type_amounts.get(
                name, self.global_amounts
            )

            percentile = np.searchsorted(
                reference,
                group["amount"].to_numpy(),
                side="right",
            ) / len(reference)

            result.loc[
                group.index, "amount_type_percentile"
            ] = percentile

        if not np.isfinite(result.to_numpy()).all():
            raise ValueError(
                "Candidate features contain invalid values."
            )

        return result[CANDIDATES]


def load_splits():
    txns = pd.read_parquet(SEED_PATH)

    txns = txns.sort_values(
        "step", kind="stable"
    )

    train = txns.loc[
        txns["step"].between(1, 323)
    ].copy()

    val = txns.loc[
        txns["step"].between(324, 378)
    ].copy()

    # Do not use the test portion for candidate selection.

    print("Training rows:", len(train))
    print("Training frauds:", int(train["isFraud"].sum()))

    print("Validation rows:", len(val))
    print("Validation frauds:", int(val["isFraud"].sum()))

    return train, val


def build_baseline(train, val):
    history_columns = [
        "nameOrig", "nameDest", "step", "amount"
    ]

    X_train = make_features(train).drop(
        columns="txn_id"
    )

    X_val = make_features(
        val,
        history=train[history_columns],
    ).drop(columns="txn_id")

    assert X_train.shape[1] == 29
    assert X_val.shape[1] == 29

    assert X_train.columns.equals(X_val.columns)
    assert X_train.index.equals(train.index)
    assert X_val.index.equals(val.index)

    assert np.isfinite(X_train.to_numpy()).all()
    assert np.isfinite(X_val.to_numpy()).all()

    return X_train, X_val


def profile_candidates(
    candidates, baseline, labels
):
    rows = []

    for name in CANDIDATES:
        values = candidates[name]

        correlations = baseline.corrwith(
            values
        ).abs().dropna()

        if correlations.empty:
            closest = None
            correlation = None
        else:
            closest = correlations.idxmax()
            correlation = float(correlations.max())

        # Evaluate both score directions descriptively.
        # These are validation diagnostics, not tuned models.
        ap_positive = average_precision_score(
            labels, values
        )

        ap_negative = average_precision_score(
            labels, -values
        )

        rows.append({
            "feature": name,
            "missing": int(values.isna().sum()),
            "infinite": int(
                np.isinf(values.to_numpy()).sum()
            ),
            "unique_values": int(values.nunique()),
            "zero_fraction": float(values.eq(0).mean()),
            "legitimate_mean": float(
                values[labels == 0].mean()
            ),
            "fraud_mean": float(
                values[labels == 1].mean()
            ),
            "legitimate_median": float(
                values[labels == 0].median()
            ),
            "fraud_median": float(
                values[labels == 1].median()
            ),
            "closest_existing_feature": closest,
            "absolute_pearson_correlation": correlation,
            "ap_positive_direction": float(ap_positive),
            "ap_negative_direction": float(ap_negative),
        })

    return pd.DataFrame(rows)


def evaluate_model(
    name, X_train, X_val, y_train, y_val
):
    print(f"\nRunning: {name}", flush=True)

    # Identical settings across all experiments.
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=42,
        n_jobs=4,
    )

    model.fit(X_train, y_train)

    scores = model.predict_proba(X_val)[:, 1]

    result = {
        "experiment": name,
        "feature_count": X_train.shape[1],
        "pr_auc": float(
            average_precision_score(y_val, scores)
        ),
        "roc_auc": float(
            roc_auc_score(y_val, scores)
        ),
    }

    print(
        f"PR-AUC: {result['pr_auc']:.6f} | "
        f"ROC-AUC: {result['roc_auc']:.6f}",
        flush=True,
    )

    return result


def main():
    train, val = load_splits()

    y_train = train["isFraud"]
    y_val = val["isFraud"]

    print("\nGenerating frozen baseline features...")

    X_train, X_val = build_baseline(train, val)

    print("Baseline predictors:", X_train.shape[1])

    transformer = CandidateFeatures().fit(train)

    C_train = transformer.transform(train)
    C_val = transformer.transform(val)

    profiles = profile_candidates(
        C_val, X_val, y_val
    )

    print("\nCandidate feature profiles:")
    print(profiles.to_string(index=False))

    rows = []

    rows.append(evaluate_model(
        "baseline",
        X_train,
        X_val,
        y_train,
        y_val,
    ))

    for name in CANDIDATES:
        rows.append(evaluate_model(
            name,
            pd.concat([X_train, C_train[[name]]], axis=1),
            pd.concat([X_val, C_val[[name]]], axis=1),
            y_train,
            y_val,
        ))

    rows.append(evaluate_model(
        "all_candidates",
        pd.concat([X_train, C_train], axis=1),
        pd.concat([X_val, C_val], axis=1),
        y_train,
        y_val,
    ))

    results = pd.DataFrame(rows)

    baseline_ap = results.loc[
        results["experiment"] == "baseline",
        "pr_auc",
    ].iloc[0]

    results["delta_pr_auc"] = (
        results["pr_auc"] - baseline_ap
    )

    results["delta_pr_auc_pp"] = (
        results["delta_pr_auc"] * 100
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(OUTPUT_PATH, index=False)
    profiles.to_csv(PROFILE_PATH, index=False)

    print("\nFINAL RESULTS")
    print(
        results.sort_values(
            "pr_auc", ascending=False
        ).round(6).to_string(index=False)
    )

    print(f"\nSaved results: {OUTPUT_PATH}")
    print(f"Saved profiles: {PROFILE_PATH}")

    print("\nVW-26 experiment completed.")


if __name__ == "__main__":
    main()
