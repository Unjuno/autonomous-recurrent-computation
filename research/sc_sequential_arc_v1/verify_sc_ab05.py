"""Verification for SC-AB05 focused memory/order length/width pilot."""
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
    rows = list(csv.DictReader((HERE / "sc_ab05_main_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "sc_ab05_main_summary.json").read_text(encoding="utf-8"))["summary"]
    tasks = ("delayed_first", "last_token", "pos1", "alternating_order", "mean_all")
    widths = (32, 64)
    expected = {f"{t}_w{w}" for t in tasks for w in widths}
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        for k in ("val_nmse_L8", "test_nmse_L8", "test_nmse_L4", "test_nmse_L16",
                  "test_raw_mse_L8", "test_raw_mse_L4", "test_raw_mse_L16"):
            if not np.isfinite(float(r[k])):
                bad.append((r["variant"], r["seed"], k))
    checks.append(("SC-AB05 10 variants (5 tasks x2 widths) x5 seeds=50 finite runs",
                   len(rows) == 50 and set(by) == expected and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        w = int(r["width"])
        mac = 12 * w * w + 8 * w
        if (int(r["params"]) != w * w or int(r["mac_per_example"]) != mac or
                int(r["train_L"]) != 8 or int(r["autonomous_T"]) != 4):
            bad.append((r["variant"], r["seed"]))
    checks.append(("SC-AB05 params/MAC accounting (train L8+T4, eval L4/8/16)", not bad))
    bad = []
    for v, rs in by.items():
        s = summ[v]
        if s["n"] != 5 or abs(s["test_nmse_L8_mean"] -
                             float(np.mean([float(r["test_nmse_L8"]) for r in rs]))) > 1e-9 or \
           abs(s["test_nmse_L16_mean"] -
               float(np.mean([float(r["test_nmse_L16"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("SC-AB05 summary recomputes from50 rows", not bad))
    def m(task, width, key):
        return summ[f"{task}_w{width}"][key]
    checks.append(("SC-AB05 seen L=8: all10 task/width variants pass5/5 (NMSE<=0.01); "
                   "width64 lower mean L8 NMSE than width32 on every task",
                   all(summ[f"{t}_w{w}"]["pass_L8"] == 5 for t in tasks for w in widths) and
                   all(m(t, 64, "test_nmse_L8_mean") < m(t, 32, "test_nmse_L8_mean")
                       for t in tasks)))
    checks.append(("SC-AB05 held-out length L16 fails broadly: pass_L16 only last_token1/5 "
                   "(both widths), delayed_first/pos1/alternating/mean_all 0/5; delayed_first "
                   "NMSE jumps from L8 3.9e-5(w64) to L16 2.699 (~69000x), pos1 4e-5->2.177, "
                   "alternating 4e-5->0.157(w64) ~3930x; no OOD length generalization",
                   m("last_token", 32, "pass_L16") == 1 and m("last_token", 64, "pass_L16") == 1 and
                   all(summ[f"{t}_w{w}"]["pass_L16"] == 0
                       for t in ("delayed_first", "pos1", "alternating_order", "mean_all")
                       for w in widths) and
                   m("delayed_first", 64, "test_nmse_L16_mean") > 1000.0 * m("delayed_first", 64, "test_nmse_L8_mean") and
                   m("pos1", 64, "test_nmse_L16_mean") > 1000.0 * m("pos1", 64, "test_nmse_L8_mean") and
                   m("alternating_order", 64, "test_nmse_L16_mean") > 1000.0 * m("alternating_order", 64, "test_nmse_L8_mean")))
    checks.append(("SC-AB05 held-out length L4: recency-dominated last_token succeeds "
                   "(w32 0.000113, w64 1.9e-5), while delayed_first/pos1/mean_all fail "
                   "(~0.52-1.006); alternating_order partial 0.085; width64 reduces held-out L16 "
                   "alternating error to0.157 vs w32 0.497 (~3.2x better) but still0/5 pass",
                   m("last_token", 32, "test_nmse_L4_mean") < 0.001 and
                   m("last_token", 64, "test_nmse_L4_mean") < 0.001 and
                   m("delayed_first", 64, "test_nmse_L4_mean") > 0.9 and
                   m("pos1", 64, "test_nmse_L4_mean") > 0.9 and
                   m("mean_all", 64, "test_nmse_L4_mean") > 0.5 and
                   m("alternating_order", 64, "test_nmse_L4_mean") < 0.1 and
                   m("alternating_order", 64, "test_nmse_L16_mean") < 0.5 * m("alternating_order", 32, "test_nmse_L16_mean")))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
