"""PS08 confirmation: resource-quality accounting with 20-seed width-14 vs width-28 runs.

Reads ps02_confirm20_w14_runs.csv (new 20-seed width14 confirmation, seeds 8801-8820)
and ps02_confirm20_runs.csv (same seeds width28) plus existing 3-seed width56 pilot.
Computes dense-matrix inference resources: params=w^2, MAC/example=horizon*w^2
(horizon 8), training updates 6000, and compares shared joint vs non-shared
three-model single-task baselines at the same width. Archived accounting only.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
HORIZON = 8
UPDATES = 6000
BATCH = 32


def load(fn):
    return list(csv.DictReader(open(HERE / fn, encoding="utf-8")))


def stats(rows, w):
    mac_ex = HORIZON * w * w
    return {
        "n": len(rows), "width": w, "params_per_model": w * w,
        "inference_mac_per_example": mac_ex,
        "training_updates": UPDATES,
        "training_mac_estimate": UPDATES * BATCH * 3 * mac_ex,
        "pass_active": int(sum(r["pass_active_001"] == "True" for r in rows)),
        "median_max_active_nmse": float(np.median([float(r["max_active_nmse"]) for r in rows])),
        "max_max_active_nmse": float(np.max([float(r["max_active_nmse"]) for r in rows])),
        "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rows])),
    }


def main():
    w14 = load("ps02_confirm20_w14_runs.csv")
    w28 = load("ps02_confirm20_runs.csv")
    w56 = load("ps02_pilot_w56_runs.csv")
    configs = {}
    for w, rows in ((14, w14), (28, w28), (56, w56)):
        configs[f"independent_w{w}_joint"] = stats([r for r in rows if r["mode"] == "joint"], w)
    # non-shared baseline at width28 and width14: 3 separate single-task models
    for w, rows in ((14, w14), (28, w28)):
        singles = [r for r in rows if r["mode"].startswith("single_")]
        st = stats(singles, w)
        st["models_total"] = 3
        st["total_params_three_models"] = 3 * w * w
        st["total_inference_mac_per_example_three_models_horizon8"] = 3 * HORIZON * w * w
        st["per_mode"] = {}
        for m in ("single_u2", "single_v2", "single_w2"):
            st["per_mode"][m] = {"n": sum(r["mode"] == m for r in rows),
                                 "pass": int(sum(r["pass_active_001"] == "True" for r in rows if r["mode"] == m)),
                                 "median_max_active_nmse": float(np.median([float(r["max_active_nmse"]) for r in rows if r["mode"] == m]))}
        configs[f"nonshared_single_w{w}"] = st
    # groups width28 confirm20 for quality reference
    grows = load("ps02_confirm20_groups_runs.csv")
    for g in ("common", "heterogeneous"):
        rs = [r for r in grows if r.get("group") == g and r["mode"] == "joint"]
        if rs:
            configs[f"{g}_w28_joint"] = stats(rs, 28)
    joint14 = configs["independent_w14_joint"]
    joint28 = configs["independent_w28_joint"]
    passing = {k: v for k, v in configs.items() if k.endswith("_joint") and v["pass_active"] == v["n"]}
    out = {
        "study": "ps08_resource_confirm", "horizon": HORIZON,
        "seeds_w14_w28": list(range(8801, 8821)), "seeds_w56": [8701, 8702, 8703],
        "configs": configs,
        "seeds_all_pass_joint_configs": list(passing.keys()),
        "min_params_all_pass_joint": min((v["params_per_model"], k) for k, v in passing.items()) if passing else None,
        "paired_w14_vs_w28_joint": {
            "pass_active_w14": joint14["pass_active"], "pass_active_w28": joint28["pass_active"],
            "median_max_active_nmse_w14": joint14["median_max_active_nmse"],
            "median_max_active_nmse_w28": joint28["median_max_active_nmse"],
            "params_ratio_w14_over_w28": (14 * 14) / (28 * 28),
            "mac_ratio_w14_over_w28": (14 * 14) / (28 * 28),
            "quality_w14_better_median": joint14["median_max_active_nmse"] < joint28["median_max_active_nmse"],
        },
        "shared_vs_nonshared_w14": {
            "shared_params": 14 * 14, "nonshared_params_3models": 3 * 14 * 14,
            "shared_mac_horizon8": HORIZON * 14 * 14,
            "nonshared_mac_3models_horizon8": 3 * HORIZON * 14 * 14,
            "shared_pass_active": joint14["pass_active"], "nonshared_pass_counts": configs["nonshared_single_w14"]["per_mode"],
        },
        "limits": "Archived dense-matrix accounting; single task family, 20 seeds at widths 14/28, 3 seeds at width56; MAC counts matmul only at horizon 8; wall times under CPU worker load; not Transformer comparison.",
    }
    (HERE / "PS08_RESOURCE_CONFIRM.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
