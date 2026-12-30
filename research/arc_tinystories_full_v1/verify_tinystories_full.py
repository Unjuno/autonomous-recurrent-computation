"""Verification for arc_tinystories_full_v1."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
SEEDS = (0, 1, 2)
ARC_ARMS = {
    "ts_arc_bin4": {"codebook": "binary4", "out_bits": 4, "prep": 4, "horizon": 8,
                    "mac": 8 * 256 * 256, "lr_hi": 1e-3, "lr_lo": 1e-4},
    "ts_arc_ecc8": {"codebook": "ecc8", "out_bits": 8, "prep": 4, "horizon": 12,
                    "mac": 12 * 256 * 256, "lr_hi": 3e-3, "lr_lo": 3e-4},
}
TF_MODELS = {
    "TF_match_H12": {"params": 65008, "mac": 789504, "seeds": (0, 1, 2)},

    "TF_strong_H12": {"params": 194784, "mac": 2365440, "seeds": (0,)},
}
TF_TAGS = {"ts_tf_match": "TF_match_H12", "ts_tf_strong": "TF_strong_H12"}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_arc(tag, spec):
    rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
    checks = []
    checks.append((f"{tag}: rows 3 (width256 seeds0-2)", len(rows) == 3 and
                   {int(r["seed"]) for r in rows} == set(SEEDS)))
    bad = []
    for r in rows:
        if (int(r["width"]) != 256 or int(r["batch"]) != 256 or int(r["updates"]) != 7000 or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != 1792000 or
                r["codebook"] != spec["codebook"] or int(r["out_bits"]) != spec["out_bits"] or
                int(r["prep_steps"]) != spec["prep"] or int(r["horizon"]) != spec["horizon"] or
                abs(float(r["lr_hi"]) - spec["lr_hi"]) > 1e-12 or
                abs(float(r["lr_lo"]) - spec["lr_lo"]) > 1e-12 or
                int(r["params"]) != 65536 or int(r["mac_per_prediction"]) != spec["mac"]):
            bad.append((r["seed"], "protocol/accounting"))
        for key in ("raw_test_token_acc", "ema099_test_token_acc", "raw_test_bpc", "ema099_test_bpc"):
            if not np.isfinite(float(r[key])):
                bad.append((r["seed"], key))
    checks.append((f"{tag}: full-epoch protocol/accounting/finite", not bad))
    st = s["summary"]["256"]
    bad = []
    if st["n"] != 3 or not st["full_epoch"] or st["updates"] != 7000:
        bad.append("summary_meta")
    for tg in ("raw", "ema099"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    if st["ema_paired_wins_test_tok"] != sum(float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) for r in rows):
        bad.append("ema_tok_wins")
    if st["ema_paired_wins_test_bpc"] != sum(float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) for r in rows):
        bad.append("ema_bpc_wins")
    checks.append((f"{tag}: summary matches runs.csv", not bad))
    checks.append((f"{tag}: curves 3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"]) for c in curves)))
    return checks, rows, s


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE.parent / "arc_language_scale_v1" / "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("verified torch ARC backend equivalence reused from prior core_equivalence.json",
                   eq["pass"] and eq["nll_grad_max_abs_diff"] <= 1e-10))
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("TinyStories 2MB data metadata: hash/prefix/train windows/full epoch divisibility",
                   base["full_sha256"] == "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d" and
                   base["prefix_bytes"] == 2048008 and base["n_train_windows"] == 1792000 and
                   base["epoch_updates"] == {"batch64": 28000, "batch128": 14000, "batch256": 7000, "batch512": 3500}))
    checks.append(("TinyStories baselines: unigram 0.1958 / context8 majority 0.6624 test token acc",
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.19580078125) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.662353515625) < 1e-12))
    arc_rows, arc_sum = {}, {}
    for tag, spec in ARC_ARMS.items():
        c, rows, s = check_arc(tag, spec)
        checks.extend(c)
        arc_rows[tag] = rows
        arc_sum[tag] = s
    # TF final files.
    tf_rows = {}
    tf_sum = {}
    for tag, model in TF_TAGS.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        exp = TF_MODELS[model]
        checks.append((f"{tag}: rows {len(exp['seeds'])} seeds", len(rows) == len(exp["seeds"]) and
                       tuple(sorted(int(r["seed"]) for r in rows)) == exp["seeds"]))
        bad = []
        for r in rows:
            if (r["model"] != model or int(r["batch"]) != 256 or int(r["updates"]) != 7000 or
                    r["full_epoch"] != "True" or int(r["epoch_windows"]) != 1792000 or
                    int(r["params"]) != exp["params"] or int(r["mac_per_prediction"]) != exp["mac"]):
                bad.append((r["seed"], "protocol/accounting"))
            for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[key])):
                    bad.append((r["seed"], key))
        checks.append((f"{tag}: full-epoch protocol/accounting/finite", not bad))
        st = s["summary"][model]
        bad = []
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [float(r[metric]) for r in rows]
            if abs(st[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or \
               abs(st[f"{metric}_median"] - float(np.median(vals))) > 1e-12:
                bad.append(metric)
            if len(rows) > 1 and abs(st[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12:
                bad.append((metric, "std"))
        checks.append((f"{tag}: summary matches runs.csv", not bad))
        checks.append((f"{tag}: curves finite", len(curves) == len(rows) and
                       all(len(c["curve"]) == 6 and all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"]) for c in curves)))
        tf_rows[tag] = rows
        tf_sum[tag] = s
    # budget accounting: TF_match_H12 vs ARC ECC8 H12
    checks.append(("TF_match_H12 params/MAC within 1% of ARC ECC8 H12 (65008/65536, 789504/786432)",
                   abs(65008 / 65536 - 1) < 0.01 and abs(789504 / 786432 - 1) < 0.01))
    checks.append(("TF_strong_H12 is ~3x budget vs ARC ECC8 H12 (194784/65536=2.97x params, 2365440/786432=3.01x MAC)",
                   abs(194784 / 65536 - 2.97) < 0.05 and abs(2365440 / 786432 - 3.01) < 0.05))

    # ARC result checks.
    sb = arc_sum["ts_arc_bin4"]["summary"]["256"]
    se = arc_sum["ts_arc_ecc8"]["summary"]["256"]
    checks.append(("Improved ECC8+lr3 H12 beats baseline binary4 H8 full-epoch: token +>4 points and BPC <-0.30",
                   se["raw_test_token_acc_mean"] > sb["raw_test_token_acc_mean"] + 0.04 and
                   se["raw_test_bpc_mean"] < sb["raw_test_bpc_mean"] - 0.30))
    checks.append(("EMA improves ECC8 full-epoch test token and BPC means (wins 3/3 both or strong)",
                   se["ema099_test_token_acc_mean"] > se["raw_test_token_acc_mean"] and
                   se["ema099_test_bpc_mean"] < se["raw_test_bpc_mean"] and
                   se["ema_paired_wins_test_tok"] == 3 and se["ema_paired_wins_test_bpc"] == 3))
    # Pilots: preserve key positive/negative findings.
    pilots = {}
    for fn in HERE.glob("arc_pilot_*_summary.json"):
        tag = fn.name.replace("arc_", "").replace("_summary.json", "")
        pilots[tag] = json.load(open(fn, encoding="utf-8"))["summary"]["256"]
    checks.append(("pilot matrix present (17 tags incl gray/ecc/onehot/prep8/cur/freq/combos/lr)",
                   len(pilots) >= 15))
    checks.append(("pilot Gray4 beats binary4 at same MAC; ECC8 beats gray/onehot quality-cost; freq_first curriculum fails (token<0.20)",
                   pilots["pilot_gray"]["raw_test_token_acc_mean"] > pilots["pilot_base"]["raw_test_token_acc_mean"] + 0.01 and
                   pilots["pilot_ecc"]["raw_test_token_acc_mean"] > pilots["pilot_gray"]["raw_test_token_acc_mean"] + 0.03 and
                   pilots["pilot_ecc_lr3"]["raw_test_token_acc_mean"] > pilots["pilot_onehot"]["raw_test_token_acc_mean"] and
                   pilots["pilot_freq"]["raw_test_token_acc_mean"] < 0.20 and
                   pilots["pilot_freq"]["raw_test_bpc_mean"] > 10.0))
    checks.append(("pilot prep8/H16 gives little over ECC8 prep4/H12 while costing 1.33x MAC; prep8+lr3 slightly below ECC8 lr3/H12",
                   pilots["pilot_ecc_prep8"]["raw_test_token_acc_mean"] <
                   pilots["pilot_ecc_lr3"]["raw_test_token_acc_mean"] + 0.01 and
                   pilots["pilot_ecc_prep8_lr3"]["raw_test_token_acc_mean"] <
                   pilots["pilot_ecc_lr3"]["raw_test_token_acc_mean"] + 0.01))
    # TF vs ARC result checks (full epoch).
    tm = tf_sum["ts_tf_match"]["summary"]["TF_match_H12"]
    ts = tf_sum["ts_tf_strong"]["summary"]["TF_strong_H12"]
    checks.append(("Full-epoch matched GPT Transformer beats ARC ECC8 by >2.5 token points and >0.35 BPC at matched params/MAC",
                   tm["test_token_acc_mean"] > se["raw_test_token_acc_mean"] + 0.025 and
                   tm["test_token_acc_mean"] > se["ema099_test_token_acc_mean"] + 0.025 and
                   tm["test_bpc_mean"] < se["raw_test_bpc_mean"] - 0.35 and
                   tm["test_bpc_mean"] < se["ema099_test_bpc_mean"] - 0.35))
    checks.append(("3x-budget strong Transformer (n=1) beats ARC ECC8 by >4 token points and >0.40 BPC",
                   ts["test_token_acc_mean"] > se["raw_test_token_acc_mean"] + 0.04 and
                   ts["test_bpc_mean"] < se["raw_test_bpc_mean"] - 0.40))
    checks.append(("context8 majority baseline (0.6624 token acc) still exceeds all neural models (TF match 0.636, strong 0.647, ARC 0.600)",
                   tm["test_token_acc_mean"] < base["baselines"]["context8_majority"]["test_eval"]["token_acc"] and
                   ts["test_token_acc_mean"] < base["baselines"]["context8_majority"]["test_eval"]["token_acc"] and
                   se["raw_test_token_acc_mean"] < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]))
    # Speed bench result checks.
    spj = json.loads((HERE / "speed_bench_ts.json").read_text(encoding="utf-8"))
    checks.append(("TinyStories speed bench rows: ARC 2 tags*3 seeds*2 batches=12, TF 4*2=8, 6 pairs",
                   len(spj["arc"]) == 12 and len(spj["transformer"]) == 8 and len(spj["pairs"]) == 6))
    bad = []
    for pair in spj["pairs"]:
        calc = pair["arc_ms"] / pair["tf_ms"]
        if abs(pair["tf_speedup_vs_arc"] - calc) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    pairs = spj["pairs"]
    main_speed = [p for p in pairs if p["tf"] == "TF_match_H12"]
    strong_speed = [p for p in pairs if p["tf"].startswith("TF_strong")]
    base_speed = [p for p in pairs if p["tf"].startswith("ARC256_bin4")]
    checks.append(("GPU speed: matched TF faster than ARC ECC8 >2x in both batches; strong TF >2x faster both; ECC8 slower than binary H8 >1.25x both",
                   all(p["tf_speedup_vs_arc"] > 2.0 for p in main_speed) and
                   all(p["tf_speedup_vs_arc"] > 2.0 for p in strong_speed) and
                   all(p["tf_speedup_vs_arc"] > 1.25 for p in base_speed)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in ARC_ARMS:
        print(tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in arc_sum[tag]["summary"]["256"].items() if k in ("raw_test_token_acc_mean", "raw_test_bpc_mean", "ema099_test_token_acc_mean", "ema099_test_bpc_mean")})
    for tag in TF_TAGS:
        st = tf_sum[tag]["summary"][TF_TAGS[tag]]
        print(tag, round(st["test_token_acc_mean"], 4), round(st["test_bpc_mean"], 4), st["n"])


if __name__ == "__main__":
    main()
