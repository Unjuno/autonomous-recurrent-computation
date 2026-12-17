"""Pre-run freeze for h08_rl_basis_transfer_v5."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h08_rl_basis_transfer_v5"
CONFIG = ROOT / "configs" / "h08_rl_basis_transfer_v5.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_transfer_v5"))
M1 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.5, -0.5, 1.0]], dtype=np.float64)
M2 = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, -0.5, 1.0]], dtype=np.float64)
M3 = np.array([[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]], dtype=np.float64)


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
    dp = ARCHIVE / "data" / "h08rl_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    n_tr, n_pr, n_va, n_te = int(cfg["train_rows"]), int(cfg["probe_rows"]), int(cfg["validation_rows"]), int(cfg["test_rows"])
    raw = rng.uniform(-1.0, 1.0, (n_tr + n_pr + n_va + n_te, 2))
    slices = {"train": slice(0, n_tr), "probe": slice(n_tr, n_tr + n_pr), "validation": slice(n_tr + n_pr, n_tr + n_pr + n_va), "test": slice(n_tr + n_pr + n_va, n_tr + n_pr + n_va + n_te)}
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    for split, sl in slices.items():
        payload[f"raw_{split}"] = raw[sl]
        b = basis(raw[sl])
        payload[f"P_task1_{split}"] = b @ M1
        payload[f"P_task2_{split}"] = b @ M2
        payload[f"P_task3_{split}"] = b @ M3
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H08_RL_BASIS_TRANSFER_V5.md",
        "research/adaptive_self_organization/configs/h08_rl_basis_transfer_v5.json",
        "research/adaptive_self_organization/src/h08rl_freeze.py",
        "research/adaptive_self_organization/src/h08rl_runner.py",
        "research/adaptive_self_organization/src/h08rl_archive_manifest.py",
        "research/adaptive_self_organization/src/h08rl_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h08_rl_basis_transfer_v5", "stage": "explore_rl_pretrain_scheduling",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H08/R07 RL-scheduled multi-task basis pretraining and held-out transfer v5 before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "learning_budget_authorization": cfg["learning_budget_authorization"],
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {"path": "data/h08rl_dataset.npz", "sha256_raw": raw_hash(dp), "bytes": dp.stat().st_size, "data_seed": int(cfg["data_seed"])},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h08rl_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h08rl_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
