"""PS08 exploratory resource-quality accounting from existing PS02 runs (zero new compute).

Reads PS02 pilot CSVs (independent group widths 14/28/56, common/heterogeneous width28),
computes dense-matrix inference MACs/example = horizon * width^2, parameters = width^2,
and reports quality vs resources. Archival accounting only; not a general scaling law.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HORIZON = 8


def stats(path, label):
    rows = list(csv.DictReader(open(HERE / path, encoding="utf-8")))
    if "group" in rows[0]:
        rows = [r for r in rows if r.get("group") == "independent" or r.get("group") == "common" or r.get("group") == "heterogeneous"]
    # handle ps02_pilot files (no group) vs groups file
    out = {}
    groups = sorted({r.get("group", "independent") for r in rows})
    for g in groups:
        if g is None:
            g = "independent"
        rs = [r for r in rows if (r.get("group") or "independent") == g and r["mode"] in ("joint", "joint")]
        if not rs:
            continue
        w = int(rs[0]["width"])
        reps = 1000
        params = w * w
        mac_ex = HORIZON * w * w
        out[g] = {
            "n": len(rs), "width": w, "params": params,
            "inference_mac_per_example": mac_ex,
            "training_updates": int(rs[0]["updates"]),
            "training_mac_estimate": int(rs[0]["updates"]) * 32 * 3 * mac_ex,
            "median_max_active_nmse": float(np.median([float(r["max_active_nmse"]) for r in rs])),
            "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
            "pass_active": int(sum(r["pass_active_001"] == "True" for r in rs)),
        }
    return out


def main():
    sources = {}
    for p in ("ps02_pilot_runs.csv", "ps02_pilot_w14_runs.csv", "ps02_pilot_w56_runs.csv"):
        sources[p] = stats(p, p)
    # groups file contains common & heterogeneous joint plus singles; filter joint
    rows = list(csv.DictReader(open(HERE / "ps02_pilot_groups_runs.csv", encoding="utf-8")))
    gs = {}
    for g in ("common", "heterogeneous"):
        rs = [r for r in rows if r["group"] == g and r["mode"] == "joint"]
        w = int(rs[0]["width"])
        mac_ex = HORIZON * w * w
        gs[g] = {"n": len(rs), "width": w, "params": w * w, "inference_mac_per_example": mac_ex,
                 "training_updates": int(rs[0]["updates"]),
                 "training_mac_estimate": int(rs[0]["updates"]) * 32 * 3 * mac_ex,
                 "median_max_active_nmse": float(np.median([float(r["max_active_nmse"]) for r in rs])),
                 "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
                 "pass_active": int(sum(r["pass_active_001"] == "True" for r in rs))}
    src = {}
    # independent width14/28/56 from the three files
    for w, fn in ((14, "ps02_pilot_w14_runs.csv"), (28, "ps02_pilot_runs.csv"), (56, "ps02_pilot_w56_runs.csv")):
        rs = [r for r in csv.DictReader(open(HERE / fn, encoding="utf-8")) if r["mode"] == "joint"]
        mac_ex = HORIZON * w * w
        src[f"independent_w{w}"] = {
            "n": len(rs), "width": w, "params": w * w, "inference_mac_per_example": mac_ex,
            "training_updates": int(rs[0]["updates"]),
            "training_mac_estimate": int(rs[0]["updates"]) * 32 * 3 * mac_ex,
            "median_max_active_nmse": float(np.median([float(r["max_active_nmse"]) for r in rs])),
            "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
            "pass_active": int(sum(r["pass_active_001"] == "True" for r in rs)),
        }
    src.update(gs)
    # summary: among exploration joint configs passing all seeds, min resources; note nonmonotonic
    passing = {k: v for k, v in src.items() if v["pass_active"] == v["n"]}
    out = {"study": "ps08_resource_pilot", "horizon": HORIZON, "source": "existing PS02 exploration runs (3 seeds each)",
           "configs": src,
           "passing_configs": list(passing.keys()),
           "min_params_passing": min((v["params"], k) for k, v in passing.items()),
           "min_inference_mac_passing": min((v["inference_mac_per_example"], k) for k, v in passing.items()),
           "limits": "Exploratory 3-seed width28-family accounting only; not equal-quality Transformer comparison, not a scaling law."}
    (HERE / "PS08_RESOURCE_PILOT.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
