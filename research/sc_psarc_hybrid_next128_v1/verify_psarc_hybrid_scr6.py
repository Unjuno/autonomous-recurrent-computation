"""Verification for 1000-update K/prep validation screens of derived PS-ARC hybrid."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
TAG = "scr6_1000"
VARIANTS = [
    "psarc_head_k5_w417_p16", "psarc_head_k6_w387_p16",
    "psarc_head_k7_w361_p16", "psarc_head_k10_w308_p16",
    "psarc_head_k6_w387_p17", "psarc_head_k6_w387_p18",
    "psarc_head_k6_w387_p19", "psarc_head_k6_w387_p20",
]


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    rows = list(csv.DictReader((HERE / f"psarc_hybrid_next128_{TAG}_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / f"psarc_hybrid_next128_{TAG}_summary.json").read_text(encoding="utf-8"))
    by = {r["variant"]: r for r in rows}
    bad = []
    for v in VARIANTS:
        r = by.get(v)
        if r is None:
            bad.append((v, "missing"))
            continue
        exp = {
            "seed": "0", "learn_embed": "False", "learn_head": "True",
            "tied": "False", "tied_div_beta": "False", "batch": "4096",
            "updates": "1000", "epoch_windows": "4096000", "full_epoch": "False",
            "context": "8", "vocab": "16", "out_bits": "15", "init": "orth",
            "inject_scale": "7.0", "ema_decays": "",
        }
        ok = all(r.get(k) == val for k, val in exp.items())
        ok = ok and abs(float(r["lr_hi"]) - 1.5e-3) < 1e-12 and abs(float(r["lr_lo"]) - 1.5e-4) < 1e-12
        n, k, prep = int(r["width"]), int(r["cycle"]), int(r["prep"])
        ok = ok and int(r["params"]) == (1 + k) * n * n + 16 * n + 16
        ok = ok and int(r["mac_per_prediction"]) == (8 + prep) * n * n + 16 * n
        for key in ("final_train_loss", "val_ce", "val_bpc", "val_token_acc",
                    "test_ce", "test_bpc", "test_token_acc", "tau_val",
                    "val_bpc_cal", "test_bpc_cal", "wall_seconds"):
            ok = ok and np.isfinite(float(r[key]))
        ok = ok and abs(float(r["tau_val"]) - 1.0) < 1e-12
        ok = ok and abs(float(r["val_bpc_cal"]) - float(r["val_bpc"])) < 1e-12
        ok = ok and abs(float(r["test_bpc_cal"]) - float(r["test_bpc"])) < 1e-12
        if not ok:
            bad.append((v, "protocol/accounting/finite"))
    checks.append(("all 8 variants identical 1000-update seed0 p16/beta7/lr1.5e-3->1.5e-4 "
                   "protocol, params/MAC accounting, finite, tau1.0 no calibration change",
                   len(rows) == 8 and set(by) == set(VARIANTS) and not bad))
    for v in VARIANTS:
        r = by[v]
        s = summ["summary"][v]
        ok = (int(s["n"]) == 1 and
              abs(float(s["val_token_acc_mean"]) - float(r["val_token_acc"])) < 1e-12 and
              abs(float(s["val_bpc_mean"]) - float(r["val_bpc"])) < 1e-9 and
              abs(float(s["test_token_acc_mean"]) - float(r["test_token_acc"])) < 1e-12 and
              abs(float(s["test_bpc_mean"]) - float(r["test_bpc"])) < 1e-9 and
              abs(float(s["wall_seconds_mean"]) - float(r["wall_seconds"])) < 1e-9)
        if not ok:
            bad.append((v, "summary mismatch"))
    checks.append(("summary JSON per-variant means match runs CSV", not bad))
    k5, k6, k7, k10 = (by[f"psarc_head_k{k}_w{w}_p16"]
                       for k, w in ((5, 417), (6, 387), (7, 361), (10, 308)))
    checks.append(("K sweep p16 1000u: K5 lowest val BPC1.370029 (val token0.681885), "
                   "K6 val token0.683105/BPC1.372798 and best test token0.691284/BPC1.356022, "
                   "K7 worse1.376757, K10 worse1.402575 -> K5/K6 validation split, K6 retained "
                   "from full-epoch selection (no clear K win)",
                   abs(float(k5["val_bpc"]) - 1.3700293612030368) < 1e-9 and
                   abs(float(k5["val_token_acc"]) - 0.681884765625) < 1e-12 and
                   abs(float(k6["val_token_acc"]) - 0.68310546875) < 1e-12 and
                   abs(float(k6["val_bpc"]) - 1.3727975939513244) < 1e-9 and
                   abs(float(k6["test_token_acc"]) - 0.6912841796875) < 1e-12 and
                   abs(float(k6["test_bpc"]) - 1.3560223201948407) < 1e-9 and
                   float(k5["val_bpc"]) < float(k6["val_bpc"]) <
                   float(k7["val_bpc"]) < float(k10["val_bpc"]) and
                   float(k5["val_token_acc"]) < float(k6["val_token_acc"]) > float(k7["val_token_acc"]) > float(k10["val_token_acc"]) and
                   float(k6["test_bpc"]) < float(k5["test_bpc"]) < float(k7["test_bpc"]) < float(k10["test_bpc"])))
    p16, p17, p18, p19, p20 = (by[f"psarc_head_k6_w387_p{p}"] for p in (16, 17, 18, 19, 20))
    # p16 is the scr1k_b7 baseline from scr1k_b7 tag; here p16 is rerun in this tag.
    checks.append(("prep sweep 16-20 at K6 1000u: p16 highest val token0.683105 and lowest val "
                   "BPC1.372798; p17 val0.677856/1.384217 (test BPC1.353875 slightly better), "
                   "p18-20 worse val BPC1.3885-1.3890 -> prep16 retained, no prep increase",
                   abs(float(p16["val_token_acc"]) - 0.68310546875) < 1e-12 and
                   abs(float(p16["val_bpc"]) - 1.3727975939513244) < 1e-9 and
                   abs(float(p17["val_bpc"]) - 1.384217241968615) < 1e-9 and
                   abs(float(p17["test_bpc"]) - 1.3538749448161678) < 1e-9 and
                   float(p16["val_token_acc"]) > float(p17["val_token_acc"]) and
                   float(p16["val_bpc"]) < float(p17["val_bpc"]) <
                   float(p18["val_bpc"]) < float(p20["val_bpc"]) <
                   float(p19["val_bpc"]) and
                   float(p17["test_bpc"]) < float(p16["test_bpc"]) <
                   float(p18["test_bpc"]) < float(p20["test_bpc"]) < float(p19["test_bpc"])))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
