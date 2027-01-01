"""Verification for derived hybrid + nonparametric context8 memory decoder receipts."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
ALPHAS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
KS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)
MS = (0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    names = ["memory_decoder_s0_raw.json", "memory_decoder_s2_ema995.json",
             "memory_decoder_s3_ema995.json",
             "memory_decoder_s0_nextnext.json", "memory_decoder_s2_nextnext.json",
             "memory_decoder_s3_nextnext.json"]
    js = {n: load(n) for n in names}
    bad = []
    for n, j in js.items():
        g = j["grid"]
        ok = (j["study"] == "sc_psarc_hybrid_memory_decoder_v2" and
              j["variant"] == "psarc_head_k6_w387_p16" and
              "NOT Original ARC" in j["architecture"] and
              len(g) == len(ALPHAS) * len(KS) * len(MS) and
              {(r["alpha"], r["k"], r["m"]) for r in g} ==
              {(a, k, m) for a in ALPHAS for k in KS for m in MS} and
              all(np.isfinite(r["val"]["bpc"]) and np.isfinite(r["val"]["token_acc"])
                  for r in g) and
              len(j["empirical_smoothed_only"]["grid"]) == len(MS) and
              j["empirical_smoothed_only"]["val_bpc_selected"]["m"] == 1.0)
        min_bpc = min(g, key=lambda r: (r["val"]["bpc"], -r["val"]["token_acc"]))
        max_tok = max(g, key=lambda r: (r["val"]["token_acc"], -r["val"]["bpc"]))
        sb = j["selected_val_bpc"]
        st = j["selected_val_token"]
        fp = j["fixed_prior_alpha0.9_k4_m1"]
        grow = [r for r in g if (r["alpha"], r["k"], r["m"]) == (0.9, 4.0, 1.0)]
        ok = ok and (sb["alpha"], sb["k"], sb["m"]) == (min_bpc["alpha"], min_bpc["k"], min_bpc["m"])
        ok = ok and abs(sb["val"]["bpc"] - min_bpc["val"]["bpc"]) < 1e-12
        ok = ok and abs(sb["val"]["token_acc"] - min_bpc["val"]["token_acc"]) < 1e-12
        ok = ok and (st["alpha"], st["k"], st["m"]) == (max_tok["alpha"], max_tok["k"], max_tok["m"])
        ok = ok and abs(st["val"]["token_acc"] - max_tok["val"]["token_acc"]) < 1e-12
        ok = ok and len(grow) == 1 and fp is not None
        ok = ok and abs(fp["val"]["bpc"] - grow[0]["val"]["bpc"]) < 1e-12
        ok = ok and abs(fp["val"]["token_acc"] - grow[0]["val"]["token_acc"]) < 1e-12
        ok = ok and j["selection_rule"].startswith("val BPC minimum")
        if not ok:
            bad.append(n)
    checks.append(("all 6 receipts complete 343-point grid, validation-only selection is exact "
                   "grid minimum BPC / maximum token, fixed prior row consistent, no test selection",
                   not bad))
    # Next128 raw model matches verified full-epoch CSV.
    rows = list(csv.DictReader((HERE / "psarc_hybrid_next128_full_p16_b7_lr15_runs.csv").open(encoding="utf-8")))
    rows += list(csv.DictReader((HERE / "psarc_hybrid_next128_full_p16_b7_lr15_s23_runs.csv").open(encoding="utf-8")))
    by = {int(r["seed"]): r for r in rows}
    raw_ok = True
    for fname, seed, prefix in (
            ("memory_decoder_s0_raw.json", 0, ""),
            ("memory_decoder_s2_ema995.json", 2, "ema0995_"),
            ("memory_decoder_s3_ema995.json", 3, "ema0995_")):
        j = js[fname]
        r = by[seed]
        raw_ok = raw_ok and j["dataset"] == "next128" and j["seed"] == seed
        raw_ok = raw_ok and abs(j["raw_model"]["val"]["token_acc"] - float(r[prefix + "val_token_acc"])) < 1e-12
        raw_ok = raw_ok and abs(j["raw_model"]["val"]["bpc"] - float(r[prefix + "val_bpc"])) < 1e-6
        raw_ok = raw_ok and abs(j["raw_model"]["test"]["token_acc"] - float(r[prefix + "test_token_acc"])) < 1e-12
        raw_ok = raw_ok and abs(j["raw_model"]["test"]["bpc"] - float(r[prefix + "test_bpc"])) < 1e-6
        raw_ok = raw_ok and (
            (prefix == "" and j["weights"] == "raw") or
            (prefix == "ema0995_" and j["weights"] == "ema0995"))
    checks.append(("next128 raw_model in all 3 receipts matches verified full-epoch CSV "
                   "(s0 raw, s2/s3 EMA.995) within float tolerance", raw_ok))
    # Memory table stats/accounting.
    badm = []
    for n, j in js.items():
        nextnext = j["dataset"] == "nextnext128"
        m = j["memory"]
        exp_unique = 1066942 if nextnext else 990672
        exp_train = 25165824 if nextnext else 20971520
        exp_seen_v = 0.9803466796875 if nextnext else 0.9781494140625
        exp_seen_t = 0.98046875 if nextnext else 0.9781494140625
        exp_sv = 2401.2545166015625 if nextnext else 1954.2337646484375
        exp_st = 2421.855224609375 if nextnext else 2055.9947509765625
        ok = (j["train_windows"] == exp_train and
              m["unique_contexts"] == exp_unique and
              m["table_values"] == exp_unique * 16 and
              m["key_count_bytes_estimate"] == exp_unique * 72 and
              abs(m["seen_fraction_val"] - exp_seen_v) < 1e-12 and
              abs(m["seen_fraction_test"] - exp_seen_t) < 1e-12 and
              abs(m["support_mean_val"] - exp_sv) < 1e-9 and
              abs(m["support_mean_test"] - exp_st) < 1e-9 and
              m["build_wall_seconds"] > 0 and j["total_wall_seconds"] > m["build_wall_seconds"])
        if not ok:
            badm.append(n)
    checks.append(("memory accounting exact for both slices: next128 990,672 keys/15,850,752 "
                   "counts/71,328,384 bytes, support val/test 1954/2056, seen97.81%; nextnext "
                   "1,066,942 keys/17,071,072 counts/76,819,824 bytes, support2401/2422, seen98.03/98.05%",
                   not badm))
    # Exact next128 selected and fixed results.
    exp_next = {
        "memory_decoder_s0_raw.json": ((0.9, 4.0, 0.25), 1.1321585855920144, 0.72705078125,
                                       1.1253428341885776, 0.735595703125,
                                       (0.9, 4.0, 1.0), 1.139459508670081, 0.72705078125,
                                       1.13158237217824, 0.735107421875),
        "memory_decoder_s2_ema995.json": ((0.9, 4.0, 0.25), 1.1291717873926392, 0.7275390625,
                                          1.1232344405925256, 0.736083984375,
                                          (0.9, 4.0, 1.0), 1.1366701948693492, 0.7265625,
                                          1.1294215409217823, 0.7349853515625),
        "memory_decoder_s3_ema995.json": ((0.9, 4.0, 0.25), 1.1305540767574391, 0.728271484375,
                                          1.124313528566101, 0.735595703125,
                                          (0.9, 4.0, 1.0), 1.1380182799663836, 0.7274169921875,
                                          1.1305172523683809, 0.7354736328125),
    }
    ok = True
    for n, (h, vb, vt, tb, tt, fh, fvb, fvt, ftb, ftt) in exp_next.items():
        j = js[n]
        s, f = j["selected_val_bpc"], j["fixed_prior_alpha0.9_k4_m1"]
        ok = ok and (s["alpha"], s["k"], s["m"]) == h
        ok = ok and abs(s["val"]["bpc"] - vb) < 1e-9 and abs(s["val"]["token_acc"] - vt) < 1e-12
        ok = ok and abs(s["test"]["bpc"] - tb) < 1e-9 and abs(s["test"]["token_acc"] - tt) < 1e-12
        ok = ok and (f["alpha"], f["k"], f["m"]) == fh
        ok = ok and abs(f["val"]["bpc"] - fvb) < 1e-9 and abs(f["val"]["token_acc"] - fvt) < 1e-12
        ok = ok and abs(f["test"]["bpc"] - ftb) < 1e-9 and abs(f["test"]["token_acc"] - ftt) < 1e-12
    checks.append(("next128 validation selects (alpha.9,k4,m.25) for all3: test token/BPC "
                   "s0(raw)0.735596/1.125343, s2 0.736084/1.123234, s3 0.735596/1.124314; "
                   "fixed prior(.9,4,1) test0.735107-0.735474/1.129422-1.131582; raw model "
                   "0.716431-0.718506/1.225064-1.238394", ok))
    # Exact nextnext cross-slice results.
    exp_nn = {
        "memory_decoder_s0_nextnext.json": (
            (0.7083740234375, 1.25210723022877, 0.7017822265625, 1.2514763880225588),
            (0.9, 2.0, 0.25), 1.1305580025806599, 0.732421875, 1.123650956811405, 0.7298583984375,
            (0.9, 4.0, 1.0), 1.1377458891654908, 0.7313232421875, 1.1303011407801566, 0.7281494140625),
        "memory_decoder_s2_nextnext.json": (
            (0.7083740234375, 1.2393279108067832, 0.703857421875, 1.2371561385548107),
            (0.9, 2.0, 0.25), 1.131267090468161, 0.733642578125, 1.1204654102482767, 0.7286376953125,
            (0.9, 4.0, 1.0), 1.1374286039179737, 0.73291015625, 1.1267756147456092, 0.7269287109375),
        "memory_decoder_s3_nextnext.json": (
            (0.7113037109375, 1.2472159387904131, 0.7044677734375, 1.24033800893534),
            (0.9, 2.0, 0.25), 1.1355860677848988, 0.73291015625, 1.1229963145742745, 0.727783203125,
            (0.9, 4.0, 1.0), 1.1421519449710225, 0.73095703125, 1.1291360315548058, 0.72705078125),
    }
    ok = True
    for n, (raw, h, vb, vt, tb, tt, fh, fvb, fvt, ftb, ftt) in exp_nn.items():
        j = js[n]
        s, f = j["selected_val_bpc"], j["fixed_prior_alpha0.9_k4_m1"]
        ok = ok and j["dataset"] == "nextnext128"
        ok = ok and abs(j["raw_model"]["val"]["token_acc"] - raw[0]) < 1e-12
        ok = ok and abs(j["raw_model"]["val"]["bpc"] - raw[1]) < 1e-9
        ok = ok and abs(j["raw_model"]["test"]["token_acc"] - raw[2]) < 1e-12
        ok = ok and abs(j["raw_model"]["test"]["bpc"] - raw[3]) < 1e-9
        ok = ok and (s["alpha"], s["k"], s["m"]) == h
        ok = ok and abs(s["val"]["bpc"] - vb) < 1e-9 and abs(s["val"]["token_acc"] - vt) < 1e-12
        ok = ok and abs(s["test"]["bpc"] - tb) < 1e-9 and abs(s["test"]["token_acc"] - tt) < 1e-12
        ok = ok and (f["alpha"], f["k"], f["m"]) == fh
        ok = ok and abs(f["val"]["bpc"] - fvb) < 1e-9 and abs(f["val"]["token_acc"] - fvt) < 1e-12
        ok = ok and abs(f["test"]["bpc"] - ftb) < 1e-9 and abs(f["test"]["token_acc"] - ftt) < 1e-12
    checks.append(("nextnext128 cross-slice (hybrid trained next128, memory adapted from "
                   "nextnext train): raw test0.701782-0.704468/1.237156-1.251476; val selects "
                   "(.9,k2,m.25) all3 -> test token0.727783-0.729858/BPC1.120465-1.123651, "
                   "val BPC1.130558-1.135586; fixed prior test0.726929-0.728149/1.126776-1.130301",
                   ok))
    nn_bad = []
    for n in names[3:]:
        j = js[n]
        if not (j["fixed_prior_alpha0.9_k4_m1"]["val"]["bpc"] >
                j["selected_val_bpc"]["val"]["bpc"] and
                j["raw_model"]["test"]["bpc"] > j["selected_val_bpc"]["test"]["bpc"]):
            nn_bad.append(n)
    checks.append(("memory blend improves validation/test BPC over raw model on all 6 receipts "
                   "and selected BPC improves over fixed prior on all 6", not nn_bad))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
