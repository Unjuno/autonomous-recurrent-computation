"""Verification for SC-AB05 extended key-value/overwrite/distractor pilot."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / "sc_ab05kv_main_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "sc_ab05kv_main_summary.json").read_text(encoding="utf-8"))["summary"]
    tasks = ("assoc2", "assoc3", "overwrite2", "distractor")
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["task"], []).append(r)
        for k, v in r.items():
            if k.startswith(("val_nmse", "test_nmse", "test_raw_mse")) and v != "":
                if not np.isfinite(float(v)):
                    bad.append((r["task"], r["seed"], k))
    checks.append(("SC-AB05kv 4 tasks x5 paired seeds=20 finite runs",
                   len(rows) == 20 and set(by) == set(tasks) and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        if r["task"] == "distractor":
            for k in ("L5", "L11", "L33", "L64", "L256", "L1024"):
                if f"test_nmse_{k}" not in r or r[f"test_nmse_{k}"] == "":
                    bad.append(("distractor", k))
            if r["train_ks"] != "[2, 4, 8]" or r["eval_ks"] != "[2, 8, 30, 61, 253, 1021]":
                bad.append(("distractor", "ks"))
        elif int(r["width"]) != 64 or int(r["params"]) != 4096 or \
             int(r["updates"]) != 800 or int(r["batch"]) != 128:
            bad.append((r["task"], r["seed"], "protocol"))
    checks.append(("SC-AB05kv task protocols and distractor length65/256/1024 fields present", not bad))
    bad = []
    for task in tasks:
        rs = by[task]
        s = summ[f"{task}_w64"]
        if s["n"] != 5:
            bad.append(task)
        else:
            for k, v in s.items():
                if k.endswith("_mean") and k[:-5] in rs[0] and rs[0][k[:-5]] != "":
                    basek = k[:-5]
                    vals = [float(r[basek]) for r in rs if r.get(basek, "") != ""]
                    if abs(v - float(np.mean(vals))) > 1e-9:
                        bad.append((task, k))
    checks.append(("SC-AB05kv summary recomputes from20 rows", not bad))
    def mv(task, key):
        return summ[f"{task}_w64"][key + "_mean"]
    def pv(task, key):
        return summ[f"{task}_w64"][key + "_pass_count"]
    checks.append(("SC-AB05kv associative retrieval fails multilkey: assoc2 0/5 pass mean0.1414, "
                   "assoc3 0/5 pass mean0.6510; overwrite2 (repeated keys, latest value) succeeds "
                   "5/5 at0.000284 -> overwrite/repeated-key works while flexible 2-3 key association fails",
                   pv("assoc2", "test_nmse_L5") == 0 and mv("assoc2", "test_nmse_L5") > 0.1 and
                   pv("assoc3", "test_nmse_L7") == 0 and mv("assoc3", "test_nmse_L7") > 0.5 and
                   pv("overwrite2", "test_nmse_L9") == 5 and mv("overwrite2", "test_nmse_L9") < 0.001))
    checks.append(("SC-AB05kv distractor memory works at trained lengths L5/L11 (5/5 pass, "
                   "0.000576/0.002065) but fails all held-out long lengths L33/64/256/1024 "
                   "(0/5 pass; means1.590/6.139/4.632/4.380; raw MSE jumps ~3e-5->0.328 at L64) -> "
                   "severe long-context retention failure by width64 sequential ARC",
                   pv("distractor", "test_nmse_L5") == 5 and pv("distractor", "test_nmse_L11") == 5 and
                   mv("distractor", "test_nmse_L5") < 0.001 and mv("distractor", "test_nmse_L11") < 0.003 and
                   all(pv("distractor", f"test_nmse_{L}") == 0 for L in ("L33", "L64", "L256", "L1024")) and
                   all(mv("distractor", f"test_nmse_{L}") > 1.0 for L in ("L33", "L64", "L256", "L1024")) and
                   mv("distractor", "test_nmse_L33") > 500.0 * mv("distractor", "test_nmse_L11") and
                   mv("distractor", "test_raw_mse_L64") > 0.3 and
                   mv("distractor", "test_raw_mse_L5") < 0.0001))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
