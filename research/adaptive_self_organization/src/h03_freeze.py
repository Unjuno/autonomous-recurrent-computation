"""Pre-run freeze for h03_intermittent_plasticity_v1: fresh dataset + manifest."""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h03_intermittent_plasticity_v1"
CONFIG = ROOT / "configs" / "h03_plasticity_v1.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_plasticity_v1"))
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def family_targets(raw: np.ndarray, family: str) -> np.ndarray:
    u, v = raw[:, 0], raw[:, 1]
    old, current = 0.5 * v, 0.5 * u
    values = []
    for _ in range(6):
        nxt = 0.7 * current + 0.2 * old + 0.2 * current * old
        old, current = current, nxt
        values.append(current)
    if family == "polynomial":
        out = [0.5 * u * u, 0.5 * u * v, 0.5 * u * u * u]
    elif family == "nonpolynomial":
        out = [0.5 * np.sin(np.pi * u), 0.5 * np.abs(v), 0.5 * u / (1.0 + v * v)]
    elif family == "recurrent":
        out = [values[1], values[3], values[5]]
    elif family == "mixed":
        out = [0.5 * u * u, 0.5 * np.sin(np.pi * u), values[5]]
    else:
        raise ValueError(family)
    return np.column_stack(out)


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    data_path = ARCHIVE / "data" / "h03_dataset.npz"
    if data_path.exists():
        raise SystemExit("dataset already exists; refusing to overwrite frozen dataset")
    rng = np.random.default_rng(int(config["data_seed"]))
    raw = rng.uniform(-1.0, 1.0, (4608, 2))
    payload = {
        "raw_train": raw[:2048], "raw_validation": raw[2048:2560], "raw_test": raw[2560:],
        "seed": np.array(int(config["data_seed"]), dtype=np.int64),
    }
    for family in FAMILIES:
        for split, sl in (("train", slice(0, 2048)), ("validation", slice(2048, 2560)),
                          ("test", slice(2560, 4608))):
            payload[f"{family}_{split}"] = family_targets(raw[sl], family)
    np.savez_compressed(data_path, **payload)

    text_files = [
        "research/adaptive_self_organization/preregistration/H03_INTERMITTENT_PLASTICITY_V1.md",
        "research/adaptive_self_organization/configs/h03_plasticity_v1.json",
        "research/adaptive_self_organization/src/h03_freeze.py",
        "research/adaptive_self_organization/src/h03_runner.py",
        "research/adaptive_self_organization/src/h03_archive_manifest.py",
        "research/adaptive_self_organization/src/h03_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size}
               for rel in text_files}
    manifest = {
        "study": "ARC-AOS",
        "version": "h03_intermittent_plasticity_v1",
        "stage": "explore",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H03/R09 intermittent-plasticity plan, config, scripts and fresh dataset before any new learning launch",
        "prior_learning_attempts": int(config["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(config["new_learning_attempts"]),
        "global_learning_run_cap": int(config["global_learning_run_cap"]),
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {
            "path": "data/h03_dataset.npz",
            "sha256_raw": raw_hash(data_path),
            "bytes": data_path.stat().st_size,
            "data_seed": int(config["data_seed"]),
            "rows": {"train": 2048, "validation": 512, "test": 2048},
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h03_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": str(data_path), "dataset_sha256": manifest["dataset"]["sha256_raw"],
                      "manifest": str(EXP_OUT / "h03_manifest.json"),
                      "text_files": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
