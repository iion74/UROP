"""Run five independent train-sample-seed policy experiments sequentially.

Prefix generation is resumable; rerunning this command continues incomplete
seeds and skips completed reports. No two experiment jobs run concurrently.

The repository already contains the published reports and models. To retrain
instead of reusing them, point --output-root, --model-root and
--summary-output at a new directory.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from experiments.analyze_sequential_answer_gain_multiseed import EXPECTED_COUNTS
from experiments.evaluate_answer_gain_search_policy import DATASETS, ROOT

TRAIN_ROWS = 2000


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--output-root", type=Path, default=ROOT / "analysis" / "sequential_multiseed")
    parser.add_argument("--model-root", type=Path, default=Path("data/models/sequential_answer_gain_multiseed"))
    parser.add_argument("--summary-output", type=Path,
                        default=ROOT / "analysis" / "sequential_answer_gain_multiseed.json")
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Specify at least three distinct training-sample seeds")
    return args


def _row_count(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _ready(root: Path, split: str, seed: int | None, expected: Mapping[str, int]) -> bool:
    """A prefix set is ready only if its manifest is complete AND its rows exist."""
    for dataset in DATASETS:
        manifest_path = root / f"{dataset}_{split}.manifest.json"
        rows_path = root / f"{dataset}_{split}.jsonl"
        if not manifest_path.exists() or not rows_path.exists():
            return False
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "ready" or
                manifest.get("completed_rows") != expected[dataset] or
                (seed is not None and manifest.get("query_seed") != seed) or
                _row_count(rows_path) != expected[dataset]):
            return False
    return True


def _valid_report(path: Path, model: Path, seed: int, root: Path) -> bool:
    if not path.exists() or not model.exists():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    return (
        report.get("training_sample_seed") == seed and
        report.get("training_root") == str(root) and
        report.get("training_questions") == 6000 and
        all(report.get("evaluations", {}).get("full_validation", {}).get(dataset, {}).get("questions") == count
            for dataset, count in EXPECTED_COUNTS.items())
    )


def _run(*args: str) -> None:
    command = [sys.executable, "-m", *args]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    args = _arguments()
    validation_root = ROOT / "full_validation"
    if not _ready(validation_root, "validation", None, EXPECTED_COUNTS):
        raise SystemExit(
            f"Validation prefixes are missing or incomplete under {validation_root}. "
            "Generate them first with experiments.evaluate_context_reader_aware_prefixes "
            "(see docs/REPRODUCIBILITY.md, step 4)."
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    reports: list[Path] = []
    train_counts = {dataset: TRAIN_ROWS for dataset in DATASETS}
    try:
        for seed in args.seeds:
            train_root = ROOT / f"train_pool_seed{seed}_2000"
            if not _ready(train_root, "train", seed, train_counts):
                _run(
                    "experiments.evaluate_context_reader_aware_prefixes",
                    "--datasets", *DATASETS,
                    "--split", "train",
                    "--max-queries-per-dataset", str(TRAIN_ROWS),
                    "--query-seed", str(seed),
                    "--output-root", str(train_root),
                    "--log-every", str(args.log_every),
                )
            report = args.output_root / f"policy_seed{seed}.json"
            model = args.model_root / f"policy_seed{seed}.joblib"
            if not _valid_report(report, model, seed, train_root):
                _run(
                    "experiments.evaluate_sequential_answer_gain_policy",
                    "--train-root", str(train_root),
                    "--validation-root", str(validation_root),
                    "--skip-holdout",
                    "--output", str(report),
                    "--model-out", str(model),
                    "--search-cost", "0.001",
                    "--bootstrap-samples", "2000",
                )
            else:
                print(f"seed {seed}: reusing existing report {report}", flush=True)
            reports.append(report)
        _run(
            "experiments.analyze_sequential_answer_gain_multiseed",
            "--reports", *(str(path) for path in reports),
            "--output", str(args.summary_output),
        )
    finally:
        # This job starts the frozen reader; unload it on success or failure.
        try:
            subprocess.run(["ollama", "stop", "qwen3:8b"], check=False)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
