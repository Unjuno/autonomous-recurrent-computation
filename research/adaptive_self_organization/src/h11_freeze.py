"""Pre-run freeze for h11_token_io_parity_v1."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h11_token_io_parity_v1"
CONFIG = ROOT / "configs" / "h11_token_io_parity_v1.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_token_io_v1"))


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h11_dataset.npz"
    if dp.exists(): raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(config["data_seed"]))
    def make(n, L):
        bits = rng.integers(0, 2, size=(n, L), dtype=np.int64)
        parity = bits.sum(axis=1) % 2
        target = np.where(parity == 1, 1.0, -1.0).astype(np.float64)
        return bits, target
    payload = {}
    tr, ty = make(int(config["train_rows"]), int(config["train_length"]))
    va, vy = make(int(config["val_rows"]), int(config["train_length"]))
    payload["train_tokens"], payload["train_target"] = tr, ty
    payload["val_tokens"], payload["val_target"] = va, vy
    for L in config["test_lengths"]:
        te, tey = make(int(config["test_rows"]), int(L))
        payload[f"test_tokens_{L}"], payload[f"test_target_{L}"] = te, tey
    payload["seed"] = np.array(int(config["data_seed"]), dtype=np.int64)
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H11_TOKEN_IO_PARITY_V1.md",
        "research/adaptive_self_organization/configs/h11_token_io_parity_v1.json",
        "research/adaptive_self_organization/src/h11_freeze.py",
        "research/adaptive_self_organization/src/h11_token_parity_model.py",
        "research/adaptive_self_organization/src/h11_runner.py",
        "research/adaptive_self_organization/src/h11_archive_manifest.py",
        "research/adaptive_self_organization/src/h11_verify.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {"study": "ARC-AOS", "version": "h11_token_io_parity_v1", "stage": "explore",
                "frozen_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "Freeze H11/R14/R15 token-I/O parity prototype before training",
                "prior_learning_attempts": int(config["prior_learning_attempts"]),
                "new_learning_attempts_at_freeze": 0,
                "maximum_new_learning_attempts": int(config["new_learning_attempts"]),
                "global_learning_run_cap": int(config["global_learning_run_cap"]),
                "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
                "text_files": entries,
                "dataset": {"path": "data/h11_dataset.npz", "sha256_raw": raw_hash(dp),
                            "bytes": dp.stat().st_size, "data_seed": int(config["data_seed"])},
                "environment": {"python": platform.python_version(), "numpy": np.__version__}}
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h11_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": str(dp), "dataset_sha256": manifest["dataset"]["sha256_raw"],
                      "manifest": str(EXP_OUT / "h11_manifest.json"), "text_files": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
