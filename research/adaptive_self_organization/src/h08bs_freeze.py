"""Pre-run freeze for h08_rl_basis_selection_v6."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h08_rl_basis_selection_v6"
CONFIG = ROOT / "configs" / "h08_rl_basis_selection_v6.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_selection_v6"))
U1 = np.array([[1.0, 0.15, -0.2], [-0.15, 1.0, 0.3], [0.3, -0.2, 1.0]], dtype=np.float64)
U2 = np.array([[0.9, -0.25, 0.35], [0.25, 0.95, 0.15], [-0.15, 0.3, 1.05]], dtype=np.float64)
MH = np.array([[0.85, 0.3, -0.15], [-0.3, 0.9, 0.4], [0.2, -0.25, 1.0]], dtype=np.float64)
V1 = np.array([[1.0, 0.2, 0.1], [-0.2, 0.9, 0.3], [0.15, -0.1, 1.0]], dtype=np.float64)
V2 = np.array([[0.9, -0.1, 0.3], [0.2, 1.0, -0.2], [-0.25, 0.15, 1.0]], dtype=np.float64)


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def quad_basis(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.5 * u * u, 0.5 * v * v, 0.5 * u * v])


def cubic_basis(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.5 * u * u * u, 0.5 * v * v * v, 0.5 * u * u * v])


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h08bs_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    n_tr, n_pr, n_va, n_te = int(cfg["train_rows"]), int(cfg["probe_rows"]), int(cfg["validation_rows"]), int(cfg["test_rows"])
    raw = rng.uniform(-1.0, 1.0, (n_tr + n_pr + n_va + n_te, 2))
    splits = {"train": slice(0, n_tr), "probe": slice(n_tr, n_tr + n_pr), "validation": slice(n_tr + n_pr, n_tr + n_pr + n_va), "test": slice(n_tr + n_pr + n_va, n_tr + n_pr + n_va + n_te)}
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    for split, sl in splits.items():
        r = raw[sl]
        payload[f"raw_{split}"] = r
        q = quad_basis(r)
        c = cubic_basis(r)
        payload[f"taskP1_{split}"] = q @ U1
        payload[f"taskP2_{split}"] = q @ U2
        payload[f"taskH_{split}"] = q @ MH
        payload[f"taskD1_{split}"] = c @ V1
        payload[f"taskD2_{split}"] = c @ V2
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H08_RL_BASIS_SELECTION_V6.md",
        "research/adaptive_self_organization/configs/h08_rl_basis_selection_v6.json",
        "research/adaptive_self_organization/src/h08bs_freeze.py",
        "research/adaptive_self_organization/src/h08bs_runner.py",
        "research/adaptive_self_organization/src/h08bs_archive_manifest.py",
        "research/adaptive_self_organization/src/h08bs_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h08_rl_basis_selection_v6", "stage": "explore_rl_basis_selection",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H08/R07 RL-selected primitive pretraining from candidate pool with held-out acquisition, retention and neuron-profile reuse v6 before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "learning_budget_authorization": cfg["learning_budget_authorization"],
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {"path": "data/h08bs_dataset.npz", "sha256_raw": raw_hash(dp), "bytes": dp.stat().st_size, "data_seed": int(cfg["data_seed"])},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h08bs_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h08bs_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
