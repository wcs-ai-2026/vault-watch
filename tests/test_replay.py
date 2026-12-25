import json
import time

from vaultwatch.stream.replay import SEED_PATH, iter_transactions, replay


# A tiny stand-in for score_transaction(), so these tests only check the replay.
def copy_id(txn):
    return {"txn_id": txn["txn_id"]}


def test_sends_transactions_in_time_order():
    steps = [txn["step"] for txn in iter_transactions(SEED_PATH, seed_test_only=True)]
    assert steps == sorted(steps)
    assert steps[0] > 378  # only the test period


def test_keeps_to_the_set_speed(tmp_path):
    txns = [{"txn_id": f"T{i}"} for i in range(11)]
    start = time.monotonic()
    replay(txns, tmp_path / "alerts.jsonl", rate=50, scorer=copy_id)
    assert time.monotonic() - start >= 0.19  # 10 gaps of 0.02 seconds


def test_writes_one_line_each_and_skips_bad_rows(tmp_path):
    output = tmp_path / "alerts.jsonl"
    txns = [{"txn_id": "T1"}, {}, {"txn_id": "T2"}]  # the middle one has no ID
    assert replay(txns, output, rate=1000, scorer=copy_id) == (2, 1)
    lines = output.read_text().splitlines()
    assert [json.loads(line)["txn_id"] for line in lines] == ["T1", "T2"]