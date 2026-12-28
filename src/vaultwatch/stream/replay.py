"""Replay PaySim transactions and publish scores as JSON Lines."""

import argparse
from collections.abc import Mapping
import functools
import json
import logging
import math
import os
import sys
import time
from itertools import islice
from pathlib import Path

# Avoids a libomp thread-pool crash when XGBoost loads on this Mac; must run before numpy/xgboost import.
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from ..data.split import VAL_END
from . import live
from .live import score_transaction

SEED_PATH = Path("data/seed/paysim_sample.parquet")
TEST_PATH = Path("data/processed/test.parquet")
ALERT_PATH = Path("data/live/alerts.jsonl")
DEFAULT_RATE = 10.0


def iter_transactions(path: Path, *, seed_test_only: bool = False):
    rows = pd.read_parquet(path)
    if seed_test_only:
        rows = rows.loc[rows["step"] > VAL_END]
    rows = rows.drop(columns=["isFlaggedFraud"], errors="ignore")
    if "txn_id" not in rows:
        rows["txn_id"] = [f"seed-{index:06d}" for index in rows.index]
    for row in rows.sort_values("step", kind="stable").itertuples(index=False):
        yield row._asdict()


def replay(transactions, output: Path, *, rate=DEFAULT_RATE, scorer=score_transaction):
    """Append each scored transaction, skipping invalid inputs."""
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Replay rate must be finite and positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with output.open("a", encoding="utf-8") as stream:
        next_start = time.monotonic()
        for txn in transactions:
            delay = next_start - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            next_start = time.monotonic() + 1 / rate
            try:
                line = json.dumps(scorer(txn), allow_nan=False)
            except (KeyError, OverflowError, TypeError, ValueError) as exc:
                txn_id = txn.get("txn_id") if isinstance(txn, Mapping) else None
                logging.warning("Skipping transaction %s (%s)", txn_id, exc)
                skipped += 1
                continue
            stream.write(line + "\n")
            stream.flush()
            written += 1
    return written, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Raw transaction parquet file")
    parser.add_argument("--output", type=Path, default=ALERT_PATH)
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help="Transactions per second")
    parser.add_argument("--limit", type=int, help="Maximum number of input transactions")
    parser.add_argument(
        "--stubs", action="store_true", help="Use placeholder scores instead of the real models"
    )
    parser.add_argument(
        "--models", choices=("seed", "full"), default="seed",
        help="Which trained models and tuned settings to use for real scoring",
    )
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("--rate must be finite and positive")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")

    if args.stubs:
        from .. import stubs

        scorer = stubs.score_transaction
    else:
        live._load_pipeline_models(data=args.models)  # load once, before the first transaction is sent
        scorer = functools.partial(score_transaction, data=args.models)

    path = args.input or (TEST_PATH if TEST_PATH.is_file() else SEED_PATH)
    transactions = iter_transactions(path, seed_test_only=path.resolve() == SEED_PATH.resolve())
    try:
        written, skipped = replay(islice(transactions, args.limit), args.output, rate=args.rate, scorer=scorer)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Replay failed: {exc}\n")
    print(f"Wrote {written} records to {args.output}. Skipped {skipped}.")


if __name__ == "__main__":
    main()
