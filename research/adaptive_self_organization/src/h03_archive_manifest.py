"""Write archive_manifest.csv for h03_intermittent_plasticity_v1 external archive."""
from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h03_plasticity_v1"))
OUT = ROOT / "experiments" / "h03_intermittent_plasticity_v1" / "archive_manifest.csv"


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = []
    for path in sorted(p for p in ARCHIVE.rglob("*") if p.is_file()):
        rel = path.relative_to(ARCHIVE).as_posix()
        rows.append({"relative_path": rel, "bytes": path.stat().st_size, "sha256": raw_hash(path)})
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["relative_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"files={len(rows)} bytes={sum(r['bytes'] for r in rows)} manifest={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
