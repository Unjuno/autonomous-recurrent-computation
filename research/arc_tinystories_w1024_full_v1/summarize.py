"""Print pilot/main result tables from saved ARC/TF summaries or ARC runs.csv."""
from __future__ import annotations
import csv
import glob
import json
import os
import sys


def show(pattern):
    for fn in sorted(glob.glob(pattern)):
        if fn.endswith("_runs.csv"):
            tag_base = os.path.basename(fn)[:-len("_runs.csv")]
            if os.path.exists(fn.replace("_runs.csv", "_summary.json")):
                continue
            rows = list(csv.DictReader(open(fn, encoding="utf-8")))
            for r in rows:
                vals = [
                    "raw", r["codebook"], "h" + r["horizon"], "p" + r["prep_steps"],
                    "b" + r["batch"], "u" + r["updates"],
                    "sigscale=" + r.get("sigma_scale", "?"),
                    "vtok=" + f"{float(r['raw_val_token_acc']):.4f}",
                    "vbpc=" + f"{float(r['raw_val_bpc']):.4f}",
                    "tok=" + f"{float(r['raw_test_token_acc']):.4f}",
                    "bpc=" + f"{float(r['raw_test_bpc']):.4f}",
                    "e99=" + f"{float(r['ema099_test_token_acc']):.4f}",
                    "e99bpc=" + f"{float(r['ema099_test_bpc']):.4f}",
                    "e995=" + f"{float(r['ema0995_test_token_acc']):.4f}",
                    "e995bpc=" + f"{float(r['ema0995_test_bpc']):.4f}",
                ]
                print(tag_base, " ".join(vals))
            continue
        s = json.load(open(fn, encoding="utf-8"))
        summ = s.get("summary", {})
        for key, st in summ.items():
            if "raw_test_token_acc_mean" in st:
                vals = [
                    f"tok={st['raw_test_token_acc_mean']:.4f}",
                    f"bpc={st['raw_test_bpc_mean']:.4f}",
                    f"ema={st['ema099_test_token_acc_mean']:.4f}",
                    f"emabpc={st['ema099_test_bpc_mean']:.4f}",
                ]
                if "ema0995_test_token_acc_mean" in st:
                    vals += [f"ema995={st['ema0995_test_token_acc_mean']:.4f}",
                             f"ema995bpc={st['ema0995_test_bpc_mean']:.4f}"]
                vals += [f"valtok={st['raw_val_token_acc_mean']:.4f}",
                         f"valbpc={st['raw_val_bpc_mean']:.4f}",
                         f"mac={st['mac_per_prediction']}",
                         f"h={st['horizon']}",
                         f"batch={st['batch']}",
                         f"updates={st['updates']}",
                         f"sigma_scale={st.get('sigma_scale', '?')}",
                         f"n={st['n']}"]
                print(os.path.basename(fn), st.get("codebook"), " ".join(vals))
            else:
                print(os.path.basename(fn), key,
                      f"tok={st['test_token_acc_mean']:.4f}",
                      f"bpc={st['test_bpc_mean']:.4f}",
                      f"valtok={st['val_token_acc_mean']:.4f}",
                      f"valbpc={st['val_bpc_mean']:.4f}",
                      f"params={st['params']} mac={st['mac_per_prediction']} n={st['n']}")


if __name__ == "__main__":
    show(sys.argv[1] if len(sys.argv) > 1 else "arc_{pilot,full22}_*_summary.json")
