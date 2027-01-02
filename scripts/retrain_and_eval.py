"""VW-25: One-command full retraining and evaluation pipeline."""

import argparse
import json
import os
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "data/processed/retrain"


def build_stages(output_dir, skip_split=False, skip_features=False):
    """Return the pipeline stages in execution order."""

    stages = []

    if not skip_split:
        stages.append((
            "Rebuild chronological splits",
            [
                sys.executable,
                "src/vaultwatch/data/split.py",
            ],
        ))

    if not skip_features:
        stages.append((
            "Rebuild frozen features",
            [
                sys.executable,
                "-m",
                "vaultwatch.features.build_features",
            ],
        ))

    stages.append((
        "Retrain all four models",
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from vaultwatch.models.train_full import train_all; "
                "train_all(output_dir=sys.argv[1])"
            ),
            str(output_dir),
        ],
    ))

    stages.append((
        "Tune ensemble and evaluate",
        [
            sys.executable,
            "-m",
            "vaultwatch.evaluation.evaluate",
            "--output-dir",
            str(output_dir),
        ],
    ))

    return stages


def run_stage(name, command, env):
    """Execute one stage and stop immediately on failure."""

    print("\n" + "=" * 65, flush=True)
    print(name, flush=True)
    print("=" * 65, flush=True)

    start = time.perf_counter()

    subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=True,
    )

    elapsed = time.perf_counter() - start

    print(
        f"Completed {name} in {elapsed:.2f}s",
        flush=True,
    )

    return elapsed


def write_report(output_dir, report):
    path = output_dir / "pipeline_report.json"

    path.write_text(
        json.dumps(report, indent=2) + "\n"
    )


def run_pipeline(
    skip_split=False,
    skip_features=False,
    dry_run=False,
):
    """Execute the complete pipeline in a fresh run directory."""

    if skip_features and not skip_split:
        raise ValueError(
            "--skip-features requires --skip-split."
        )

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_dir = OUTPUT_ROOT / run_id

    stages = build_stages(
        output_dir,
        skip_split,
        skip_features,
    )

    if dry_run:
        print("Pipeline dry run:")
        for index, (name, command) in enumerate(stages, 1):
            print(f"{index}. {name}")
            print("   " + repr(command))
        return

    output_dir.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()

    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"

    if sys.platform == "darwin":
        env.setdefault("OMP_NUM_THREADS", "1")

    report = {
        "run_id": run_id,
        "status": "running",
        "skip_split": skip_split,
        "skip_features": skip_features,
        "stages": [],
    }

    start = time.perf_counter()

    print(f"Run directory: {output_dir}", flush=True)

    write_report(output_dir, report)

    for name, command in stages:
        stage = {
            "name": name,
            "status": "running",
        }

        report["stages"].append(stage)
        write_report(output_dir, report)

        try:
            stage["seconds"] = run_stage(
                name, command, env
            )

            stage["status"] = "success"

        except BaseException as error:
            stage["status"] = "failed"
            stage["error"] = str(error)

            report["status"] = "failed"
            report["total_seconds"] = (
                time.perf_counter() - start
            )

            write_report(output_dir, report)
            raise

        write_report(output_dir, report)

    report["status"] = "success"

    report["total_seconds"] = (
        time.perf_counter() - start
    )

    write_report(output_dir, report)

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(
        f"Total time: "
        f"{report['total_seconds'] / 60:.2f} minutes"
    )

    print(f"Results: {output_dir}")

    print("\nGenerated artifacts:")
    print("  models/")
    print("  predictions/")
    print("  evaluation_config.json")
    print("  evaluation_report.json")
    print("  evaluation_summary.csv")
    print("  pipeline_report.json")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--skip-split",
        action="store_true",
        help="Reuse existing chronological splits.",
    )

    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Reuse existing engineered features.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show stages without executing them.",
    )

    args = parser.parse_args()

    if args.skip_features and not args.skip_split:
        parser.error(
            "--skip-features requires --skip-split"
        )

    run_pipeline(
        skip_split=args.skip_split,
        skip_features=args.skip_features,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
