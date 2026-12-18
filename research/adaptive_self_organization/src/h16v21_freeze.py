"""Pre-run freeze for h16_sync_coupled_v21 (easy periodic task, target-phase locking)."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h16_sync_coupled_v21"
CONFIG = ROOT / "configs" / "h16_sync_coupled_v21.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h16_sync_coupled_v21"))
M_B = np.array([[0.9, 0.25, -0.1], [-0.2, 0.95, 0.2], [0.15, -0.3, 1.05]], dtype=np.float64)
READ_STEPS = (2, 4, 6)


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


def periodic_easy_targets(raw):
    u, v = raw[:, 0], raw[:, 1]
    out = np.zeros((len(raw), 3), dtype=np.float64)
    for k, s in enumerate(READ_STEPS):
        out[:, k] = 0.5 * u * np.cos(np.pi * s / 6.0) + 0.5 * v * np.sin(np.pi * s / 6.0)
    return out


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h16v21_dataset.npz"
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
        payload[f"periodic_easy_{split}"] = periodic_easy_targets(r)
        payload[f"static_{split}"] = basis(r) @ M_B
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H16_SYNC_COUPLED_V21.md",
        "research/adaptive_self_organization/configs/h16_sync_coupled_v21.json",
        "research/adaptive_self_organization/src/h16_sync_model.py",
        "research/adaptive_self_organization/src/h16_sync_model_v20.py",
        "research/adaptive_self_organization/src/h16_sync_model_v21.py",
        "research/adaptive_self_organization/src/h16v21_freeze.py",
        "research/adaptive_self_organization/src/h16v21_runner.py",
        "research/adaptive_self_organization/src/h16v21_archive_manifest.py",
        "research/adaptive_self_organization/src/h16v21_verify.py",
        "research/adaptive_self_organization/src/h10_arc_jepa_v2_model.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h16_sync_coupled_v21", "stage": "explore_sync_target_lock",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H16/R18 sync mechanism v5 (easy periodic task, target-phase locking) before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "learning_budget_authorization": cfg["learning_budget_authorization"],
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {"path": "data/h16v21_dataset.npz", "sha256_raw": raw_hash(dp), "bytes": dp.stat().st_size, "data_seed": int(cfg["data_seed"])},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h16v21_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h16v21_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
