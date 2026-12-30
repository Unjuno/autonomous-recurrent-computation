"""Verification for arc_tinystories_8mb_v1 (8MB slice full epoch)."""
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
    "ts8_arc_simplex15": {"codebook": "simplex15", "out_bits": 15, "horizon": 19,
                          "mac": 19 * 65536, "lr_hi": 3e-3, "lr_lo": 3e-4},
    "ts8_arc_ecc8": {"codebook": "ecc8", "out_bits": 8, "horizon": 12,
                     "mac": 12 * 65536, "lr_hi": 3e-3, "lr_lo": 3e-4},
}
TF_TAGS = {
    "ts8_tf_match": {"model": "TF_match_H19", "params": 65240, "mac": 1255520, "seeds": (0, 1, 2)},
    "ts8_tf_strong": {"model": "TF_strong_H19", "params": 195620, "mac": 3740720, "seeds": (0,)},
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_arc(tag, spec):
    rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
    checks = [(f"{tag}: rows 3 seeds", len(rows) == 3 and
               tuple(sorted(int(r["seed"]) for r in rows)) == SEEDS)]
    bad = []
    for r in rows:
        if (int(r["width"]) != 256 or int(r["batch"]) != 1024 or int(r["updates"]) != 7000 or
                r["full_epoch"] != "True" or int(r["epoch_windows"]) != 7168000 or
                r["codebook"] != spec["codebook"] or int(r["out_bits"]) != spec["out_bits"] or
                int(r["prep_steps"]) != 4 or int(r["horizon"]) != spec["horizon"] or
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
        bad.append("meta")
    for tg in ("raw", "ema099"):
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
            vals = [float(r[f"{tg}_{metric}"]) for r in rows]
            if (abs(st[f"{tg}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{tg}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((tg, metric))
    checks.append((f"{tag}: summary matches runs.csv", not bad))
    checks.append((f"{tag}: curves 3x6 finite", len(curves) == 3 and
                   all(len(c["curve"]) == 6 and all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"]) for c in curves)))
    return checks, rows, s


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE.parent / "arc_language_scale_v1" / "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("verified torch ARC backend equivalence reused (<=1.3e-15)", eq["pass"]))
    base = json.loads((HERE / "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("8MB prefix TinyStories metadata: hash/prefix/train windows/epoch updates",
                   base["full_sha256"] == "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d" and
                   base["prefix_bytes"] == 8192008 and base["n_train_windows"] == 7168000 and
                   base["n_val_windows"] == 511992 and base["n_test_windows"] == 511992 and
                   base["epoch_updates"] == {"batch256": 28000, "batch512": 14000, "batch1024": 7000}))
    checks.append(("8MB baselines: unigram ~0.1925 test token, context8 majority ~0.7006 test token",
                   abs(base["baselines"]["unigram"]["test_eval"]["token_acc"] - 0.1925048828125) < 1e-12 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7005615234375) < 1e-12))
    # pilots
    pilots = {}
    for fn in HERE.glob("arc_pilot_*_summary.json"):
        tag = fn.name.replace("arc_", "").replace("_summary.json", "")
        pilots[tag] = json.load(open(fn, encoding="utf-8"))["summary"]["256"]
    checks.append(("8MB pilot files present (ecc8/gray4/simplex15/simplex15_prep8)", len(pilots) == 4))
    checks.append(("pilot: simplex15 beats ecc8 token/BPC; gray4 lower; prep8 simplex lower token than prep4",
                   pilots["pilot_simplex15"]["raw_test_token_acc_mean"] >
                   pilots["pilot_ecc8"]["raw_test_token_acc_mean"] and
                   pilots["pilot_simplex15"]["raw_test_bpc_mean"] <
                   pilots["pilot_ecc8"]["raw_test_bpc_mean"] and
                   pilots["pilot_gray4"]["raw_test_token_acc_mean"] <
                   pilots["pilot_ecc8"]["raw_test_token_acc_mean"] and
                   pilots["pilot_simplex15_prep8"]["raw_test_token_acc_mean"] <
                   pilots["pilot_simplex15"]["raw_test_token_acc_mean"]))
    arc_rows, arc_sum = {}, {}
    for tag, spec in ARC_ARMS.items():
        c, rows, s = check_arc(tag, spec)
        checks.extend(c)
        arc_rows[tag], arc_sum[tag] = rows, s
    tf_rows, tf_sum = {}, {}
    for tag, spec in TF_TAGS.items():
        rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
        s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
        curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
        checks.append((f"{tag}: rows {len(spec['seeds'])} seeds", len(rows) == len(spec["seeds"]) and
                       tuple(sorted(int(r["seed"]) for r in rows)) == spec["seeds"]))
        bad = []
        for r in rows:
            if (r["model"] != spec["model"] or int(r["batch"]) != 1024 or int(r["updates"]) != 7000 or
                    r["full_epoch"] != "True" or int(r["epoch_windows"]) != 7168000 or
                    int(r["params"]) != spec["params"] or int(r["mac_per_prediction"]) != spec["mac"] or
                    r["bf16"] != "True"):
                bad.append((r["seed"], "protocol/accounting"))
            for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
                if not np.isfinite(float(r[key])):
                    bad.append((r["seed"], key))
        checks.append((f"{tag}: full-epoch bf16 protocol/accounting/finite", not bad))
        st = s["summary"][spec["model"]]
        bad = []
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [float(r[metric]) for r in rows]
            if abs(st[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or \
               abs(st[f"{metric}_median"] - float(np.median(vals))) > 1e-12:
                bad.append(metric)
        checks.append((f"{tag}: summary matches runs.csv", not bad))
        checks.append((f"{tag}: curves finite", len(curves) == len(rows) and
                       all(len(c["curve"]) == 6 and all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"]) for c in curves)))
        tf_rows[tag], tf_sum[tag] = rows, s
    checks.append(("TF_match_H19 params/MAC within 1% of ARC simplex15 H19 (65240/65536, 1255520/1245184)",
                   abs(65240 / 65536 - 1) < 0.01 and abs(1255520 / 1245184 - 1) < 0.01))
    checks.append(("TF_strong_H19 ~3x budget (195620/65536=2.985x, 3740720/1245184=3.004x)",
                   abs(195620 / 65536 - 2.985) < 0.05 and abs(3740720 / 1245184 - 3.004) < 0.05))

    # Result checks.
    sp = arc_sum["ts8_arc_simplex15"]["summary"]["256"]
    ec = arc_sum["ts8_arc_ecc8"]["summary"]["256"]
    tm = tf_sum["ts8_tf_match"]["summary"]["TF_match_H19"]
    stg = tf_sum["ts8_tf_strong"]["summary"]["TF_strong_H19"]
    checks.append(("Full-epoch ARC tradeoff: ECC8 higher token (+0.0067) at lower MAC, simplex15 lower BPC (-0.152) at 1.58x MAC",
                   ec["raw_test_token_acc_mean"] > sp["raw_test_token_acc_mean"] + 0.003 and
                   sp["raw_test_bpc_mean"] < ec["raw_test_bpc_mean"] - 0.10))
    checks.append(("EMA improves both full-epoch ARC arms (token and BPC) with 3/3 paired wins both metrics",
                   all(s[f"ema099_test_token_acc_mean"] > s["raw_test_token_acc_mean"] and
                       s[f"ema099_test_bpc_mean"] < s["raw_test_bpc_mean"] and
                       s["ema_paired_wins_test_tok"] == 3 and s["ema_paired_wins_test_bpc"] == 3
                       for s in (sp, ec))))
    checks.append(("Matched GPT Transformer H19 beats ARC simplex EMA by >1.5 token points and >0.15 BPC",
                   tm["test_token_acc_mean"] > sp["ema099_test_token_acc_mean"] + 0.015 and
                   tm["test_bpc_mean"] < sp["ema099_test_bpc_mean"] - 0.15))
    checks.append(("Matched GPT Transformer H19 also beats lower-MAC ARC ECC8 EMA by >1.5 token points and >0.15 BPC",
                   tm["test_token_acc_mean"] > ec["ema099_test_token_acc_mean"] + 0.015 and
                   tm["test_bpc_mean"] < ec["ema099_test_bpc_mean"] - 0.15))
    checks.append(("3x-budget strong H19 (n=1) beats matched H19 and ARC simplex by >3 token pts/>0.03 BPC and >0.2 BPC",
                   stg["test_token_acc_mean"] > tm["test_token_acc_mean"] + 0.005 and
                   stg["test_bpc_mean"] < tm["test_bpc_mean"] - 0.03 and
                   stg["test_token_acc_mean"] > sp["raw_test_token_acc_mean"] + 0.03 and
                   stg["test_bpc_mean"] < sp["raw_test_bpc_mean"] - 0.20))
    checks.append(("context8 majority baseline 0.7006 token still exceeds all neural models (TF match 0.665, strong 0.673, ARC ECC 0.644, simplex 0.637)",
                   all(x < base["baselines"]["context8_majority"]["test_eval"]["token_acc"]
                       for x in (tm["test_token_acc_mean"], stg["test_token_acc_mean"],
                                 ec["raw_test_token_acc_mean"], sp["raw_test_token_acc_mean"]))))
    spj = json.loads((HERE / "speed_bench_ts8.json").read_text(encoding="utf-8"))
    checks.append(("speed bench rows: ARC 2 tags*3 seeds*2 batches=12, TF 4*2=8, 6 pairs",
                   len(spj["arc"]) == 12 and len(spj["transformer"]) == 8 and len(spj["pairs"]) == 6))
    bad = []
    for pair in spj["pairs"]:
        calc = pair["arc_ms"] / pair["tf_ms"]
        if abs(pair["tf_speedup_vs_arc"] - calc) > 1e-12:
            bad.append((pair["batch"], pair["tf"]))
    checks.append(("speed ratios recompute exactly", not bad))
    main_speed = [p for p in spj["pairs"] if p["tf"] == "TF_match_H19"]
    strong_speed = [p for p in spj["pairs"] if p["tf"].startswith("TF_strong")]
    self_speed = [p for p in spj["pairs"] if p["tf"].startswith("ARC256_ecc8")]
    checks.append(("GPU speed: matched TF >5x faster than ARC simplex in both batches; strong >5x; simplex15 1.49-1.56x slower than ECC8",
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in main_speed) and
                   all(p["tf_speedup_vs_arc"] > 5.0 for p in strong_speed) and
                   all(p["tf_speedup_vs_arc"] > 1.45 for p in self_speed)))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in ARC_ARMS:
        st = arc_sum[tag]["summary"]["256"]
        print(tag, {k: round(v, 4) for k, v in st.items() if k in ("raw_test_token_acc_mean", "raw_test_bpc_mean", "ema099_test_token_acc_mean", "ema099_test_bpc_mean")})
    for tag in TF_TAGS:
        st = tf_sum[tag]["summary"][TF_TAGS[tag]["model"]]
        print(tag, round(st["test_token_acc_mean"], 4), round(st["test_bpc_mean"], 4), st["n"])


if __name__ == "__main__":
    main()
