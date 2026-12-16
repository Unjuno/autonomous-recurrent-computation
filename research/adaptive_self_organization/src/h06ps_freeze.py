"""Pre-run freeze for h06_partial_sharing_v2."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h06_partial_sharing_v2"
CONFIG = ROOT / "configs" / "h06_partial_sharing_v2.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_partial_sharing_v2"))
M1 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, -0.5, 1.0]], dtype=np.float64)
M2 = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, -0.5, 1.0]], dtype=np.float64)


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def basis(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.5 * u * u, 0.5 * v * v, 0.5 * u * v])


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h06ps_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    raw = rng.uniform(-1.0, 1.0, (4608, 2))
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    payload.update(raw_train=raw[:2048], raw_validation=raw[2048:2560], raw_test=raw[2560:])
    for split, sl in [("train", slice(0, 2048)), ("validation", slice(2048, 2560)), ("test", slice(2560, 4608))]:
        b = basis(raw[sl])
        payload[f"taskA_{split}"] = b @ M1
        payload[f"taskB_{split}"] = b @ M2
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H06_PARTIAL_SHARING_V2.md",
        "research/adaptive_self_organization/configs/h06_partial_sharing_v2.json",
        "research/adaptive_self_organization/src/h06ps_freeze.py",
        "research/adaptive_self_organization/src/h06ps_runner.py",
        "research/adaptive_self_organization/src/h06ps_archive_manifest.py",
        "research/adaptive_self_organization/src/h06ps_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS",
        "version": "h06_partial_sharing_v2",
        "stage": "explore",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H06/R05 partial shared-core plus task-specific low-rank correction intervention v2 before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "global_learning_run_cap": int(cfg["global_learning_run_cap"]),
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {
            "path": "data/h06ps_dataset.npz",
            "sha256_raw": raw_hash(dp),
            "bytes": dp.stat().st_size,
            "data_seed": int(cfg["data_seed"]),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h06ps_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h06ps_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
