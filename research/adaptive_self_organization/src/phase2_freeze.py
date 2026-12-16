"""Freeze Phase 2 fusion pilot v1 plan, scripts and fresh stage datasets.

Zero task-learning attempts: generates the three fresh datasets from their
frozen seeds and writes ``phase2_manifest.json`` with canonical text hashes
and raw dataset hashes.  Run before any new learning launch.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase2_runner import (  # noqa: E402
    CONFIG_PATH,
    EXP_OUT,
    FAMILIES,
    MANIFEST_PATH,
    ROOT_ARCHIVE,
    VERSION,
    family_targets,
    raw_hash,
    text_hash,
)

TEXT_FILES = [
    "research/adaptive_self_organization/preregistration/PHASE2_FUSION_V1.md",
    "research/adaptive_self_organization/configs/phase2_fusion_v1.json",
    "research/adaptive_self_organization/src/model_prototype_v1.py",
    "research/adaptive_self_organization/src/phase2_proto_verify.py",
    "research/adaptive_self_organization/src/phase2_runner.py",
    "research/adaptive_self_organization/src/phase2_analyze.py",
    "research/adaptive_self_organization/src/phase2_verify.py",
    "research/adaptive_self_organization/src/phase2_archive_manifest.py",
    "research/adaptive_self_organization/src/phase2_freeze.py",
    "research/adaptive_self_organization/experiments/phase_02_fusion_v1/proto_verification.json",
    "research/adaptive_self_organization/experiments/phase_02_fusion_v1/proto_verification_v1_fail.json",
    "research/adaptive_self_organization/src/model.py",
    "research/adaptive_self_organization/src/model_kernel_v1.py",
    "arc/core.py",
    "research/adaptive_self_organization/configs/phase1_v1.json",
    "research/adaptive_self_organization/configs/phase1_kernel_v1.json",
    "research/adaptive_self_organization/experiments/phase_01_kernel_v1/kernel_manifest.json",
    "research/adaptive_self_organization/experiments/phase_01_kernel_v1/verification.json",
    "research/adaptive_self_organization/experiments/phase_01_kernel_v1/archive_manifest.csv",
    "research/adaptive_self_organization/experiments/phase_01_kernel_v1/README.md",
    "research/adaptive_self_organization/experiments/phase_01_exploration/selection.json",
    "research/adaptive_self_organization/experiments/phase_01_diagnostic_v1/diagnostic.json",
    "research/adaptive_self_organization/reports/PHASE1_RESULTS.md",
    "research/adaptive_self_organization/reports/PHASE1_DIAGNOSTIC_V1_RESULTS.md",
    "research/adaptive_self_organization/reports/PHASE1_KERNEL_V1_RESULTS.md",
]


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text())
    if config.get("version") != VERSION:
        raise SystemExit("unexpected config version")
    if ROOT_ARCHIVE.exists():
        existing = [p for p in ROOT_ARCHIVE.rglob("*") if p.is_file()]
        if existing:
            raise SystemExit(f"fresh phase2 archive exists and is not empty: {ROOT_ARCHIVE}")
    text_files = {}
    for rel in TEXT_FILES:
        path = REPO / rel
        if not path.exists():
            raise SystemExit(f"missing text file to freeze: {rel}")
        text_files[rel] = text_hash(path)

    datasets = {}
    for stage in ("explore", "confirm", "major"):
        seed = int(config["data_seeds"][stage])
        path = ROOT_ARCHIVE / "data" / f"{stage}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        raw = rng.uniform(-1.0, 1.0, (4608, 2))
        payload = {
            "raw_train": raw[:2048],
            "raw_validation": raw[2048:2560],
            "raw_test": raw[2560:],
            "seed": np.array(seed, dtype=np.int64),
        }
        for family in FAMILIES:
            for split, raw_split in (("train", raw[:2048]),
                                     ("validation", raw[2048:2560]),
                                     ("test", raw[2560:])):
                payload[f"{family}_{split}"] = family_targets(raw_split, family)
        np.savez_compressed(path, **payload)
        with np.load(path, allow_pickle=False) as check:
            if int(check["seed"]) != seed:
                raise SystemExit(f"{stage}: seed mismatch after write")
            for family in FAMILIES:
                for split, raw_split in (("train", raw[:2048]),
                                         ("validation", raw[2048:2560]),
                                         ("test", raw[2560:])):
                    expected = family_targets(raw_split, family)
                    if not np.array_equal(expected, check[f"{family}_{split}"]):
                        raise SystemExit(f"{stage}: target mismatch {family}/{split}")
        datasets[stage] = {
            "data_seed": seed,
            "path": f"data/{stage}.npz",
            "sha256_raw": raw_hash(path),
            "bytes": path.stat().st_size,
            "rows": {"train": 2048, "validation": 512, "test": 2048},
        }
    manifest = {
        "study": "ARC-AOS",
        "version": VERSION,
        "stage": "explore",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": ("Freeze Phase 2 prototype-fusion pilot v1 plan, config, scripts, "
                    "prior frozen state hashes and fresh datasets before any new "
                    "task-learning launch; does not alter v1/diagnostic/kernel-v1"),
        "prior_version": "phase1_kernel_v1",
        "prior_version_gate": "PASS",
        "prior_learning_runs": int(config["prior_learning_runs"]),
        "maximum_new_learning_runs": int(config["maximum_new_learning_runs"]),
        "global_learning_run_cap": int(config["global_learning_run_cap"]),
        "new_learning_attempts_at_freeze": 0,
        "hash_convention": ("text files: SHA256 of bytes with CRLF normalized to LF; "
                            "datasets: raw bytes"),
        "text_files": text_files,
        "datasets": datasets,
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "version": VERSION,
        "manifest": str(MANIFEST_PATH),
        "text_files": len(text_files),
        "datasets": {k: {"seed": v["data_seed"], "sha256_raw": v["sha256_raw"],
                         "bytes": v["bytes"]} for k, v in datasets.items()},
        "new_learning_attempts_at_freeze": 0,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
