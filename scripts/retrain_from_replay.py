"""Retrain a final policy from the published numerical train data and verify it.

Uses the Release replay arrays (artifacts/replay/) instead of the text
trajectories, repeats the paper's training procedure exactly (grouped 3-fold
OOF threshold calibration, then a full fit), and checks that the retrained
model reproduces the published model and report: training cohort hashes,
thresholds, OOF summary, validation predictions, and every full-validation
number including bootstrap confidence intervals. No LLM is called; CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.evaluate_answer_gain_search_policy import DATASETS, _model  # noqa: E402
from experiments.evaluate_sequential_answer_gain_policy import (  # noqa: E402
    _calibrate, _calibrate_late, _future_gain, _summary,
)

REPORTS = ROOT / "data/benchmarks/multihop/context_reader_aware/analysis/sequential_multiseed"
MODELS = ROOT / "data/models/sequential_answer_gain_multiseed"


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _differences(actual, expected, path: str = "") -> list[str]:
    if isinstance(expected, dict):
        keys = set(expected) | set(actual)
        return [line for key in sorted(keys) for line in (
            [f"{path}/{key}: missing"] if key not in actual or key not in expected
            else _differences(actual[key], expected[key], f"{path}/{key}"))]
    if isinstance(expected, list):
        if len(actual) != len(expected):
            return [f"{path}: length {len(actual)} != {len(expected)}"]
        return [line for i, (a, e) in enumerate(zip(actual, expected))
                for line in _differences(a, e, f"{path}[{i}]")]
    return [] if actual == expected else [f"{path}: {actual!r} != {expected!r}"]


def retrain(seed: int, replay_root: Path) -> dict:
    report = json.loads((REPORTS / f"policy_seed{seed}.json").read_text(encoding="utf-8"))
    published = joblib.load(MODELS / f"policy_seed{seed}.joblib")
    train = {dataset: _load(replay_root / f"train_pool_seed{seed}_2000" / f"{dataset}.npz")
             for dataset in DATASETS}
    problems = []
    for dataset in DATASETS:
        if tuple(train[dataset]["feature_names"]) != tuple(published["feature_names"]):
            raise ValueError(f"Feature schema mismatch: {dataset}")
        digest = hashlib.sha256("\n".join(sorted(map(str, train[dataset]["ids"]))).encode("utf-8")).hexdigest()
        if digest != report["training_cohort_by_dataset"][dataset]["selected_ids_sha256"]:
            problems.append(f"training cohort hash differs: {dataset}")

    x = np.concatenate([train[dataset]["x"] for dataset in DATASETS])
    f1 = np.concatenate([train[dataset]["f1"] for dataset in DATASETS])
    strata = np.asarray([dataset for dataset in DATASETS for _ in train[dataset]["ids"]])
    width = x.shape[-1]
    y = _future_gain(f1)
    oof = np.empty_like(y)
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for fold, (fit, test) in enumerate(folds.split(np.zeros(len(y)), strata)):
        model = _model("hgb", 42 + fold)
        model.fit(x[fit].reshape(-1, width), y[fit].reshape(-1))
        oof[test] = model.predict(x[test].reshape(-1, width)).reshape(-1, 3)
    search_cost = report["search_cost_f1_fraction"]
    thresholds, oof_summary = _calibrate(oof, f1, search_cost)
    late_threshold = _calibrate_late(oof, f1, search_cost)
    model = _model("hgb", 42)
    model.fit(x.reshape(-1, width), y.reshape(-1))

    if thresholds.tolist() != report["thresholds"]:
        problems.append(f"thresholds {thresholds.tolist()} != {report['thresholds']}")
    if late_threshold != report["late_only_threshold"]:
        problems.append("late-only threshold differs")
    problems += [f"training_oof{line}" for line in _differences(oof_summary, report["training_oof"])]

    results, max_prediction_difference = {}, 0.0
    for dataset in DATASETS:
        data = _load(replay_root / "full_validation" / f"{dataset}.npz")
        states = data["x"].reshape(-1, width)
        predictions = model.predict(states)
        max_prediction_difference = max(max_prediction_difference, float(
            np.abs(predictions - published["model"].predict(states)).max()))
        summary = json.loads(json.dumps(_summary(
            data, predictions.reshape(-1, 3), thresholds, late_threshold, 2000)))
        expected = report["evaluations"]["full_validation"][dataset]
        problems += [f"full_validation/{dataset}{line}" for line in _differences(summary, expected)]
        results[dataset] = {key: summary["policy"][key] for key in ("f1", "em", "average_total_searches")}
    if max_prediction_difference != 0.0:
        problems.append(f"validation predictions differ from the published model by {max_prediction_difference}")
    return {"seed": seed, "matches_published_model_and_report": not problems,
            "max_validation_prediction_difference": max_prediction_difference,
            "full_validation_policy": results, "differences": problems[:20]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(42, 47), default=[42, 43, 44, 45, 46])
    parser.add_argument("--replay-root", type=Path, default=ROOT / "artifacts/replay")
    args = parser.parse_args()
    outcomes = []
    for seed in args.seeds:
        outcome = retrain(seed, args.replay_root)
        outcomes.append(outcome)
        print(json.dumps(outcome, indent=2), flush=True)
    if not all(outcome["matches_published_model_and_report"] for outcome in outcomes):
        raise SystemExit("Retrained policy does not reproduce the published result")


if __name__ == "__main__":
    main()
