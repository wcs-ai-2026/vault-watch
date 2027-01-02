import importlib.util
import json
import subprocess
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "retrain_and_eval.py"
)

spec = importlib.util.spec_from_file_location(
    "retrain_and_eval", SCRIPT
)

pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def test_default_stage_order(tmp_path):
    stages = pipeline.build_stages(tmp_path)

    assert [name for name, _ in stages] == [
        "Rebuild chronological splits",
        "Rebuild frozen features",
        "Retrain all four models",
        "Tune ensemble and evaluate",
    ]


def test_skip_split(tmp_path):
    stages = pipeline.build_stages(
        tmp_path, skip_split=True
    )

    assert len(stages) == 3

    assert stages[0][0] == "Rebuild frozen features"


def test_skip_existing_features(tmp_path):
    stages = pipeline.build_stages(
        tmp_path,
        skip_split=True,
        skip_features=True,
    )

    assert len(stages) == 2

    assert stages[0][0] == "Retrain all four models"


def test_invalid_skip_combination():
    with pytest.raises(ValueError):
        pipeline.run_pipeline(
            skip_features=True,
            dry_run=True,
        )


def test_dry_run_does_not_execute(monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Dry run executed a subprocess.")

    monkeypatch.setattr(
        pipeline.subprocess,
        "run",
        unexpected_call,
    )

    pipeline.run_pipeline(dry_run=True)


def test_successful_pipeline(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline, "OUTPUT_ROOT", tmp_path
    )

    monkeypatch.setattr(
        pipeline,
        "run_stage",
        lambda *args: 1.0,
    )

    output = pipeline.run_pipeline()

    report = json.loads(
        (output / "pipeline_report.json").read_text()
    )

    assert report["status"] == "success"
    assert len(report["stages"]) == 4

    assert all(
        stage["status"] == "success"
        for stage in report["stages"]
    )


def test_pipeline_stops_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline, "OUTPUT_ROOT", tmp_path
    )

    calls = []

    def fail_stage(name, command, env):
        calls.append(name)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(
        pipeline, "run_stage", fail_stage
    )

    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run_pipeline()

    assert len(calls) == 1

    report_path = next(
        tmp_path.glob("*/pipeline_report.json")
    )

    report = json.loads(report_path.read_text())

    assert report["status"] == "failed"
    assert report["stages"][0]["status"] == "failed"


def test_runs_use_separate_directories(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        pipeline, "OUTPUT_ROOT", tmp_path
    )

    monkeypatch.setattr(
        pipeline,
        "run_stage",
        lambda *args: 0.1,
    )

    first = pipeline.run_pipeline()
    second = pipeline.run_pipeline()

    assert first != second
