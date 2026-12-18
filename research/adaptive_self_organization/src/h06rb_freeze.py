"""Pre-run freeze for h06_joint_budget_robustness_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h06_joint_budget_robustness_v1"
CONFIG = ROOT / "configs" / "h06_joint_budget_robustness_v1.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_joint_budget_robustness_v1"))
M_A = np.array([[1.0, 0.2, -0.1], [-0.25, 0.9, 0.35], [0.15, -0.2, 0.95]], dtype=np.float64)
M_B = np.array([[0.9, -0.25, 0.15], [0.3, 1.0, -0.2], [-0.1, 0.2, 0.95]], dtype=np.float64)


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


def order_easy(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.5 * u, 0.5 * v, 0.25 * (u + v)])


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h06rb_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    n_tr, n_pr, n_va, n_te = int(cfg["train_rows"]), int(cfg["probe_rows"]), int(cfg["validation_rows"]), int(cfg["test_rows"])
    raw = rng.uniform(-1.0, 1.0, (n_tr + n_pr + n_va + n_te, 2))
    slices = {
        "train": slice(0, n_tr), "probe": slice(n_tr, n_tr + n_pr),
        "validation": slice(n_tr + n_pr, n_tr + n_pr + n_va),
        "test": slice(n_tr + n_pr + n_va, n_tr + n_pr + n_va + n_te),
    }
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    for split, sl in slices.items():
        r = raw[sl]
        payload[f"raw_{split}"] = r
        payload[f"taskA_{split}"] = order_easy(r)
        payload[f"taskB_{split}"] = basis(r) @ M_B
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H06_JOINT_BUDGET_ROBUSTNESS_V1.md",
        "research/adaptive_self_organization/notes/FIRST_PRINCIPLES_2026_12_18.md",
        "research/adaptive_self_organization/configs/h06_joint_budget_robustness_v1.json",
        "research/adaptive_self_organization/src/h06rb_freeze.py",
        "research/adaptive_self_organization/src/h06rb_runner.py",
        "research/adaptive_self_organization/src/h06rb_archive_manifest.py",
        "research/adaptive_self_organization/src/h06rb_verify.py",
        "research/adaptive_self_organization/src/h16_sync_model.py",
        "research/adaptive_self_organization/src/h10_arc_jepa_v2_model.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h06_joint_budget_robustness_v1", "stage": "explore_joint_upper_bound",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H06/R05/R12 joint-budget robustness v1 (fresh seeds, 20K budget, loss normalization, epsilon-gate) before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "learning_budget_authorization": cfg["learning_budget_authorization"],
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {"path": "data/h06rb_dataset.npz", "sha256_raw": raw_hash(dp), "bytes": dp.stat().st_size, "data_seed": int(cfg["data_seed"])},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h06rb_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h06rb_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
