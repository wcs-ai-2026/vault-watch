
import pandas as pd
import numpy as np
from pathlib import Path
from .features import make_features


PROCESSED_DIR = Path("data/processed")

EXPECTED_COUNTS = {
    "train": 4463587,
    "val": 980416,
    "test": 918617
}

HISTORY_INPUT_COLUMNS = [
    "nameOrig",
    "nameDest",
    "step",
    "amount"
]


def main():

    expected_columns = None
    history = None

    for name, expected_count in EXPECTED_COUNTS.items():

        input_path = PROCESSED_DIR / f"{name}.parquet"
        output_path = PROCESSED_DIR / f"features_{name}.parquet"

        print(f"\nProcessing {name.upper()} split...")

        # Load raw transactions
        txns = pd.read_parquet(input_path)

        # Validate input transactions
        assert len(txns) == expected_count
        assert txns["txn_id"].notna().all()
        assert txns["txn_id"].is_unique
        assert txns["step"].is_monotonic_increasing
        assert "isFlaggedFraud" not in txns.columns

        # Verify chronological history
        if history is not None:
            assert history["step"].max() < txns["step"].min()

        history_count = 0 if history is None else len(history)

        print(f"Previous history: {history_count:,} transactions")

        # Generate features using previous account history
        features = make_features(
            txns,
            history=history
        )

        # Verify one feature row per transaction
        assert len(features) == len(txns)
        assert features["txn_id"].is_unique
        assert features["txn_id"].equals(txns["txn_id"])

        # Ensure prohibited columns are excluded
        prohibited_columns = [
            "isFraud",
            "isFlaggedFraud",
            "nameOrig",
            "nameDest"
        ]

        for column in prohibited_columns:
            assert column not in features.columns

        # Ensure consistent feature columns across splits
        if expected_columns is None:
            expected_columns = features.columns.tolist()
        else:
            assert features.columns.tolist() == expected_columns

        # Check for missing values
        assert not features.isna().any().any()

        # Check for invalid numerical values
        for column in features.columns:

            if column != "txn_id":
                assert pd.api.types.is_numeric_dtype(
                    features[column]
                )
                assert np.isfinite(features[column]).all()

        # Display results
        print(f"Input shape: {txns.shape}")
        print(f"Output shape: {features.shape}")
        print("Missing values: 0")
        print("Infinite values: 0")

        print(
            "Transactions with sender history:",
            features["sender_has_history"].sum()
        )

        print(
            "Transactions with receiver history:",
            features["receiver_has_history"].sum()
        )

        # Save feature dataset
        features.to_parquet(output_path, index=False)

        print(f"Saved to {output_path}")

        # Preserve only necessary columns for future history
        # Fraud labels are never included in historical state
        if name != "test":

            current_history = txns[
                HISTORY_INPUT_COLUMNS
            ].copy()

            if history is None:
                history = current_history
            else:
                history = pd.concat(
                    [history, current_history],
                    ignore_index=True
                )

            del current_history

        # Release memory
        del features, txns

    print("\nAll feature files generated successfully.")


if __name__ == "__main__":
    main()
