"""Pre-run freeze for h10_rl_rotation_rule_v6."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h10_rl_rotation_rule_v6"
CONFIG = ROOT / "configs" / "h10_rl_rotation_rule_v6.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_rl_rotation_rule_v6"))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def targets_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.25 * (u * u - v * v), 0.5 * u * v, 0.25 * (u * u + v * v)])


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h10rl_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    n_total = int(cfg["train_rows"]) + int(cfg["probe_rows"]) + int(cfg["validation_rows"]) + int(cfg["test_rows"])
    raw = rng.uniform(-1.0, 1.0, (n_total, 2))
    off = 0
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    for split, n in [
        ("train", int(cfg["train_rows"])),
        ("probe", int(cfg["probe_rows"])),
        ("validation", int(cfg["validation_rows"])),
        ("test", int(cfg["test_rows"])),
    ]:
        sl = slice(off, off + n)
        payload[f"raw_{split}"] = raw[sl]
        payload[f"targets_{split}"] = targets_np(raw[sl])
        off += n
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H10_RL_ROTATION_RULE_V6.md",
        "research/adaptive_self_organization/configs/h10_rl_rotation_rule_v6.json",
        "research/adaptive_self_organization/src/h10rl_freeze.py",
        "research/adaptive_self_organization/src/h10rl_runner.py",
        "research/adaptive_self_organization/src/h10rl_archive_manifest.py",
        "research/adaptive_self_organization/src/h10rl_verify.py",
        "research/adaptive_self_organization/src/h10_arc_jepa_v2_model.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h10_rl_rotation_rule_v6", "stage": "explore_rl_scheduling",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H10/R11 RL-adaptive equivariance-loss scheduling for rotation rule consistency v6 before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "learning_budget_authorization": cfg["learning_budget_authorization"],
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {
            "path": "data/h10rl_dataset.npz",
            "sha256_raw": raw_hash(dp),
            "bytes": dp.stat().st_size,
            "data_seed": int(cfg["data_seed"]),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h10rl_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h10rl_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
