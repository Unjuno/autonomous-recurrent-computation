"""Write a SHA256/bytes manifest of all files in the Phase 2 external archive.

Complete .npz checkpoints and per-run records remain external; GitHub receives
this manifest plus summaries, verification and hashes.  Raw bytes are hashed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase2_fusion_v1"
DEFAULT_OUT = ROOT / "experiments" / "phase_02_fusion_v1" / "archive_manifest.csv"


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    archive = args.archive.resolve()
    out = args.out.resolve()
    if not archive.exists():
        raise SystemExit(f"archive does not exist: {archive}")
    files = sorted(p for p in archive.rglob("*") if p.is_file())
    rows = []
    total_bytes = 0
    for path in files:
        size = path.stat().st_size
        total_bytes += size
        rows.append({
            "relative_path": str(path.relative_to(archive)).replace("\\", "/"),
            "bytes": size,
            "sha256": raw_hash(path),
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "archive": str(archive), "manifest": str(out),
        "files": len(rows), "bytes": total_bytes,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
