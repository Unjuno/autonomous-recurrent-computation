"""Aggregate ARC-LM result JSONs: per-seed values with mean and sample std."""
from __future__ import annotations
import json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main(tags):
    rows = []
    for tag in tags:
        p = RESULTS / f"{tag}.json"
        if not p.is_file():
            raise SystemExit(f"missing {p}")
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    out = {"tags": tags, "n": len(rows)}
    for key in ("val_bpc", "test_bpc"):
        vals = [float(r[key]) for r in rows]
        out[key] = {
            "per_seed": vals,
            "mean": float(statistics.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
            "min": float(min(vals)), "max": float(max(vals)),
        }
    out["params"] = int(rows[0]["params"])
    out["width"] = int(rows[0]["width"])
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
