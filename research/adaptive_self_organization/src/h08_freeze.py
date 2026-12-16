"""Pre-run freeze for h08_h09_basis_composite_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h08_h09_basis_composite_v1"
CONFIG = ROOT / "configs" / "h08_basis_composite_v1.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_h09_v1"))


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def targets(raw, kind):
    u, v = raw[:, 0], raw[:, 1]
    if kind == "basis":
        out = [0.5 * u * u, 0.5 * v * v, 0.5 * u * v]
    else:
        out = [0.5 * (u * u + v * v), 0.5 * (u * u - v * v), 0.5 * (u * u + u * v)]
    return np.column_stack(out)


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    data_path = ARCHIVE / "data" / "h08_dataset.npz"
    if data_path.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(config["data_seed"]))
    raw = rng.uniform(-1.0, 1.0, (4608, 2))
    payload = {"raw_train": raw[:2048], "raw_validation": raw[2048:2560],
               "raw_test": raw[2560:], "seed": np.array(int(config["data_seed"]), dtype=np.int64)}
    for kind in ("basis", "composite"):
        for split, sl in (("train", slice(0, 2048)), ("validation", slice(2048, 2560)),
                          ("test", slice(2560, 4608))):
            payload[f"{kind}_{split}"] = targets(raw[sl], kind)
    np.savez_compressed(data_path, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H08_H09_BASIS_COMPOSITE_V1.md",
        "research/adaptive_self_organization/configs/h08_basis_composite_v1.json",
        "research/adaptive_self_organization/src/h08_freeze.py",
        "research/adaptive_self_organization/src/h08_runner.py",
        "research/adaptive_self_organization/src/h08_archive_manifest.py",
        "research/adaptive_self_organization/src/h08_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS", "version": "h08_h09_basis_composite_v1", "stage": "explore",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H08/H09 hand-specified basis-composite curriculum study before training",
        "prior_learning_attempts": int(config["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(config["new_learning_attempts"]),
        "global_learning_run_cap": int(config["global_learning_run_cap"]),
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {"path": "data/h08_dataset.npz", "sha256_raw": raw_hash(data_path),
                    "bytes": data_path.stat().st_size, "data_seed": int(config["data_seed"]),
                    "rows": {"train": 2048, "validation": 512, "test": 2048}},
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h08_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": str(data_path), "dataset_sha256": manifest["dataset"]["sha256_raw"],
                      "manifest": str(EXP_OUT / "h08_manifest.json"), "text_files": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
