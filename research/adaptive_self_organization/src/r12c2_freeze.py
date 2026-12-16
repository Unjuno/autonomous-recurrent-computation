"""Pre-run freeze for zero-learning R12 circuit reuse v2 analysis."""
from __future__ import annotations
import hashlib, json, os, platform
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
EXP_OUT = ROOT / "experiments" / "r12_circuit_reuse_v2"
CONFIG = ROOT / "configs" / "r12_circuit_reuse_v2.json"
SOURCE_ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_partial_sharing_v2"))
SOURCE_MANIFEST = ROOT / "experiments" / "h06_partial_sharing_v2" / "h06ps_manifest.json"
SOURCE_ARCHIVE_MANIFEST = ROOT / "experiments" / "h06_partial_sharing_v2" / "archive_manifest.csv"


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    sm = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    bad_source = [r for r, i in sm["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    src_ds = SOURCE_ARCHIVE / sm["dataset"]["path"]
    if bad_source or not src_ds.is_file() or raw_hash(src_ds) != sm["dataset"]["sha256_raw"]:
        raise SystemExit("source H06 manifest/dataset verification failed before freeze")
    files = [
        "research/adaptive_self_organization/preregistration/R12_CIRCUIT_REUSE_V2.md",
        "research/adaptive_self_organization/configs/r12_circuit_reuse_v2.json",
        "research/adaptive_self_organization/src/r12c2_freeze.py",
        "research/adaptive_self_organization/src/r12c2_analyze.py",
        "research/adaptive_self_organization/src/r12c2_verify.py",
        "research/adaptive_self_organization/src/model_kernel_v1.py",
        "arc/core.py",
    ]
    entries = {rel: {"sha256": text_hash(REPO / rel), "bytes": (REPO / rel).stat().st_size} for rel in files}
    manifest = {
        "study": "ARC-AOS",
        "version": "r12_circuit_reuse_v2",
        "stage": "zero_new_learning_analysis",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Freeze zero-learning R12 neuron-impact circuit reuse analysis on h06_partial_sharing_v2 checkpoints before analysis",
        "prior_learning_attempts": int(cfg["prior_learning_attempts"]),
        "new_learning_attempts": 0,
        "global_learning_run_cap": int(cfg["global_learning_run_cap"]),
        "hash_convention": "text files: SHA256 of CRLF-to-LF normalized bytes; source data/checkpoints: source archive manifest raw hashes",
        "files": entries,
        "source": {
            "study": "h06_partial_sharing_v2",
            "archive": str(SOURCE_ARCHIVE),
            "source_manifest": "research/adaptive_self_organization/experiments/h06_partial_sharing_v2/h06ps_manifest.json",
            "source_manifest_raw_sha256": raw_hash(SOURCE_MANIFEST),
            "source_archive_manifest": "research/adaptive_self_organization/experiments/h06_partial_sharing_v2/archive_manifest.csv",
            "source_archive_manifest_raw_sha256": raw_hash(SOURCE_ARCHIVE_MANIFEST),
            "source_dataset_sha256_raw": sm["dataset"]["sha256_raw"],
        },
        "environment": {"python": platform.python_version()},
    }
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    (EXP_OUT / "r12c2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(EXP_OUT / "r12c2_manifest.json"), "files": len(entries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
