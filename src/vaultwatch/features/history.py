
import pandas as pd
import numpy as np


HISTORY_COLUMNS = [
    "sender_avg_amount",
    "amount_vs_sender_avg",
    "sender_txns_last_24h",
    "sender_has_history",
    "dest_is_new",
    "receiver_avg_amount",
    "receiver_txns_last_24h",
    "receiver_has_history"
]


def calculate_account_history(
    txns: pd.DataFrame,
    account_column: str,
    prefix: str
) -> pd.DataFrame:

    # Group transactions by account and hour
    account_steps = (
        txns.groupby([account_column, "step"], sort=True)
        .agg(
            step_amount=("amount", "sum"),
            step_count=("amount", "size")
        )
        .reset_index()
    )

    # Group by account
    grouped = account_steps.groupby(
        account_column, sort=False
    )

    # Historical totals excluding the current hour
    account_steps["prior_amount"] = (
        grouped["step_amount"].cumsum()
        - account_steps["step_amount"]
    )

    account_steps["prior_count"] = (
        grouped["step_count"].cumsum()
        - account_steps["step_count"]
    )

    # Historical average transaction amount
    account_steps[f"{prefix}_avg_amount"] = (
        account_steps["prior_amount"]
        / account_steps["prior_count"].replace(0, np.nan)
    ).fillna(0)

    # Whether the account has previous transaction history
    account_steps[f"{prefix}_has_history"] = (
        account_steps["prior_count"] > 0
    ).astype(np.int8)

    # Calculate transactions within the previous 24 hours
    # Window: [current step - 24, current step)
    steps = account_steps["step"].to_numpy()

    account_ids = pd.factorize(
        account_steps[account_column], sort=False
    )[0].astype(np.int64)

    # Create searchable keys that preserve account and step order
    stride = int(steps.max() - steps.min()) + 25

    keys = (
        account_ids * stride
        + steps.astype(np.int64)
        - int(steps.min())
        + 24
    )

    # Find the beginning of each 24-hour window
    left = np.searchsorted(
        keys,
        keys - 24,
        side="left"
    )

    # Cumulative transaction counts
    counts = account_steps["step_count"].to_numpy()

    cumulative_counts = np.concatenate([
        np.array([0], dtype=np.int64),
        np.cumsum(counts, dtype=np.int64)
    ])

    # Exclude transactions from the current hour
    positions = np.arange(len(account_steps))

    account_steps[f"{prefix}_txns_last_24h"] = (
        cumulative_counts[positions]
        - cumulative_counts[left]
    )

    return account_steps[[
        account_column,
        "step",
        f"{prefix}_avg_amount",
        f"{prefix}_txns_last_24h",
        f"{prefix}_has_history"
    ]]


def make_history_features(
    txns: pd.DataFrame,
    history: pd.DataFrame | None = None
) -> pd.DataFrame:

    required_columns = [
        "nameOrig",
        "nameDest",
        "step",
        "amount"
    ]

    # Handle empty input
    if txns.empty:
        return pd.DataFrame(
            index=txns.index,
            columns=HISTORY_COLUMNS,
            dtype=float
        )

    # Keep only columns required for historical calculations
    current = txns[required_columns].copy()

    # Include previous transactions when provided
    if history is not None and not history.empty:

        previous = history[required_columns]

        # Prevent overlapping or future history
        if previous["step"].max() >= current["step"].min():
            raise ValueError(
                "History must contain only steps before "
                "the current transaction batch."
            )

        combined = pd.concat(
            [previous, current],
            ignore_index=True
        )

    else:
        combined = current.reset_index(drop=True)

    # Calculate sender history
    sender_history = calculate_account_history(
        combined,
        account_column="nameOrig",
        prefix="sender"
    )

    # Calculate receiver history
    receiver_history = calculate_account_history(
        combined,
        account_column="nameDest",
        prefix="receiver"
    )

    # Match sender statistics to current transactions
    result = current.merge(
        sender_history,
        on=["nameOrig", "step"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    # Match receiver statistics to current transactions
    result = result.merge(
        receiver_history,
        on=["nameDest", "step"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    # Current amount relative to sender's historical average
    result["amount_vs_sender_avg"] = (
        result["amount"]
        / result["sender_avg_amount"].replace(0, np.nan)
    ).fillna(0)

    # Find the first observed step for each sender-receiver pair
    first_pair_step = (
        combined.groupby(
            ["nameOrig", "nameDest"],
            sort=False
        )["step"]
        .min()
        .rename("first_pair_step")
        .reset_index()
    )

    result = result.merge(
        first_pair_step,
        on=["nameOrig", "nameDest"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    # Receiver is new if the sender has never paid them
    # during a strictly earlier step
    result["dest_is_new"] = (
        result["first_pair_step"] == result["step"]
    ).astype(np.int8)

    # Select historical features only
    features = result[HISTORY_COLUMNS].copy()

    # Preserve original transaction index
    features.index = txns.index

    return features
