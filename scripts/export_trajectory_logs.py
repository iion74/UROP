"""Export the final experiment's per-question trajectory logs without third-party text.

Input: the trajectory JSONL files written by
experiments.evaluate_context_reader_aware_prefixes (full validation and the five
2,000-question train samples). Output: gzip JSONL logs that keep every model
output and measurement (per-step answer, retrieved document IDs/titles/scores,
EM/F1, support recall, policy features, latency, tokens) but drop the question
text and the evidence-chain sentences, which quote the source documents.
Questions can be joined back by ID from the official datasets.

Each exported file is checked against the published numerical replay data
when --replay-root is given.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

COHORTS = ["full_validation", *[f"train_pool_seed{seed}_2000" for seed in range(42, 47)]]
DATASETS = ("hotpotqa", "musique", "2wiki")
ACTIONS = ("vector", "planned_continue_1", "planned_continue_2", "planned_continue_3")
DROPPED_ROW_FIELDS = ("question",)


def _strip(row: dict) -> dict:
    row = {key: value for key, value in row.items() if key not in DROPPED_ROW_FIELDS}
    actions = {}
    for name, action in row["actions"].items():
        action = dict(action)
        chain = action.pop("evidence_chain", None) or []
        action["evidence_chain_clauses"] = len(chain)
        actions[name] = action
    row["actions"] = actions
    return row


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        default=Path("data/benchmarks/multihop/context_reader_aware"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/logs"))
    parser.add_argument("--replay-root", type=Path, default=Path("artifacts/replay"))
    args = parser.parse_args()
    index = []
    for cohort in COHORTS:
        split = "validation" if cohort == "full_validation" else "train"
        for dataset in DATASETS:
            source = args.source_root / cohort / f"{dataset}_{split}.jsonl"
            manifest = source.with_suffix(".manifest.json")
            target_dir = args.output_root / cohort
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"{dataset}_{split}.log.jsonl.gz"
            ids, f1, em = [], [], []
            with source.open(encoding="utf-8") as reader, \
                    gzip.open(target, "wt", encoding="utf-8", compresslevel=9) as writer:
                for line in reader:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    ids.append(str(row["id"]))
                    f1.append([float(row["actions"][name]["f1"]) for name in ACTIONS])
                    em.append([float(row["actions"][name]["em"]) for name in ACTIONS])
                    writer.write(json.dumps(_strip(row), ensure_ascii=False) + "\n")
            shutil.copyfile(manifest, target_dir / manifest.name)
            replay = args.replay_root / cohort / f"{dataset}.npz"
            verified = None
            if replay.exists():
                with np.load(replay, allow_pickle=False) as arrays:
                    verified = (list(arrays["ids"]) == ids and
                                np.array_equal(arrays["f1"], np.asarray(f1)) and
                                np.array_equal(arrays["em"], np.asarray(em)))
                if not verified:
                    raise ValueError(f"Log does not match published replay data: {cohort}/{dataset}")
            index.append({"file": str(target.relative_to(args.output_root)), "rows": len(ids),
                          "source_jsonl_sha256": _sha256(source), "sha256": _sha256(target),
                          "matches_replay_npz": verified})
            print(f"{cohort}/{dataset}: {len(ids):,} rows", flush=True)
    (args.output_root / "index.json").write_text(json.dumps({
        "removed_fields": ["question", "actions.*.evidence_chain (replaced by evidence_chain_clauses)"],
        "files": index,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
