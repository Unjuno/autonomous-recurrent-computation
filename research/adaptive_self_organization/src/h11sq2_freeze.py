"""Pre-run freeze for h11_story_qa_v2 (cross-entropy objective intervention)."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "h11_story_qa_v2"
CONFIG = ROOT / "configs" / "h11_story_qa_v2.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_story_qa_v2"))
WENT, SEP, ASK, WHERE, END = 8, 9, 10, 11, 12


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_stories(rng, n, k):
    tok = np.zeros((n, 4 * k + 4), dtype=np.int64)
    lab = np.zeros(n, dtype=np.int64)
    for i in range(n):
        persons = rng.integers(0, 4, size=k)
        places = rng.integers(4, 8, size=k)
        row = []
        loc = {}
        for p, place in zip(persons, places):
            p = int(p)
            place = int(place)
            row += [p, WENT, place, SEP]
            loc[p] = place
        choices = sorted(loc)
        qp = int(choices[int(rng.integers(0, len(choices)))])
        row += [ASK, qp, WHERE, END]
        tok[i] = row
        lab[i] = loc[qp] - 4
    return tok, lab


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    (ARCHIVE / "data").mkdir(parents=True, exist_ok=True)
    dp = ARCHIVE / "data" / "h11sq2_dataset.npz"
    if dp.exists():
        raise SystemExit("dataset exists; refusing overwrite")
    rng = np.random.default_rng(int(cfg["data_seed"]))
    payload = {"seed": np.array(int(cfg["data_seed"]), dtype=np.int64)}
    t, c = make_stories(rng, int(cfg["train_rows"]), int(cfg["train_k"]))
    payload["train_tokens"] = t
    payload["train_target"] = c
    t, c = make_stories(rng, int(cfg["val_rows"]), int(cfg["train_k"]))
    payload["val_tokens"] = t
    payload["val_target"] = c
    for k in cfg["test_ks"]:
        t, c = make_stories(rng, int(cfg["test_rows"]), int(k))
        payload[f"test_tokens_{k}"] = t
        payload[f"test_target_{k}"] = c
    np.savez_compressed(dp, **payload)
    files = [
        "research/adaptive_self_organization/preregistration/H11_STORY_QA_V2.md",
        "research/adaptive_self_organization/configs/h11_story_qa_v2.json",
        "research/adaptive_self_organization/src/h11sq2_freeze.py",
        "research/adaptive_self_organization/src/h11_story_model.py",
        "research/adaptive_self_organization/src/h11_kv_transformer_model.py",
        "research/adaptive_self_organization/src/h11_assoc_model.py",
        "research/adaptive_self_organization/src/h11sq2_runner.py",
        "research/adaptive_self_organization/src/h11sq2_archive_manifest.py",
        "research/adaptive_self_organization/src/h11sq2_verify.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS",
        "version": "h11_story_qa_v2",
        "stage": "explore",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze H11/R14/R15 story-QA cross-entropy objective intervention v2 with fresh seeds before training",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts_at_freeze": 0,
        "maximum_new_learning_attempts": int(cfg["new_learning_attempts"]),
        "global_learning_run_cap": int(cfg["global_learning_run_cap"]),
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; dataset: raw bytes",
        "text_files": entries,
        "dataset": {
            "path": "data/h11sq2_dataset.npz",
            "sha256_raw": raw_hash(dp),
            "bytes": dp.stat().st_size,
            "data_seed": int(cfg["data_seed"]),
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "h11sq2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_sha256": manifest["dataset"]["sha256_raw"], "manifest": str(EXP_OUT / "h11sq2_manifest.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
