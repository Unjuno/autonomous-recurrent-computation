"""Write archive_manifest.csv for h04_h06_aggregation_cost_v1 external archive."""
from __future__ import annotations
import csv, hashlib, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1"))
OUT = ROOT / "experiments" / "h04_h06_aggregation_cost_v1" / "archive_manifest.csv"


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows = [{"relative_path": p.relative_to(ARCHIVE).as_posix(), "bytes": p.stat().st_size, "sha256": raw_hash(p)}
            for p in sorted(x for x in ARCHIVE.rglob("*") if x.is_file())]
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["relative_path", "bytes", "sha256"])
        w.writeheader(); w.writerows(rows)
    print(f"files={len(rows)} bytes={sum(r['bytes'] for r in rows)} manifest={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
