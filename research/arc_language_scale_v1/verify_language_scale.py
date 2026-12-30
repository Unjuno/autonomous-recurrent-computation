"""Verification for arc_language_scale_v1 (context8 scaled quasi-language)."""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
WIDTHS = (64, 128, 256, 512)
SEEDS = (0, 1, 2)
LR_MAP = {"64": (3e-3, 3e-4), "128": (1e-3, 1e-4), "256": (1e-3, 1e-4), "512": (5e-4, 5e-5)}
ARC_ARMS = {
    "ctx8_prep4": {"prep": 4, "curriculum": 0},
    "ctx8_prep0": {"prep": 0, "curriculum": 0},
    "ctx8_curric": {"prep": 4, "curriculum": 4000},
}
TF_MODELS = {
    "TF_match_N64": (4076, 32000, 64),
    "TF_match_N128": (16256, 131072, 128),
    "TF_match_N256": (65752, 523776, 256),
    "TF_match_N512": (263216, 2099200, 512),
    "TF_strong_d128L4": (798480, 6373376, None),
}


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_arc_arm(tag, spec):
    rows = list(csv.DictReader((HERE / f"arc_{tag}_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / f"arc_{tag}_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / f"arc_{tag}_curves.json").read_text(encoding="utf-8"))
    out = []
    out.append((f"{tag}: rows 4*3=12", len(rows) == 12))
    out.append((f"{tag}: matrix complete",
                {(int(r["width"]), int(r["seed"])) for r in rows}
                == {(w, sd) for w in WIDTHS for sd in SEEDS}))
    bad = []
    prep = spec["prep"]
    for r in rows:
        w = int(r["width"])
        lr_hi, lr_lo = LR_MAP[str(w)]
        if (int(r["updates"]) != 10000 or int(r["batch"]) != 32 or
                int(r["context"]) != 8 or int(r["prep_steps"]) != prep or
                int(r["horizon"]) != prep + 4 or r["curriculum_steps"] != str(spec["curriculum"]) or
                abs(float(r["lr_hi"]) - lr_hi) > 1e-12 or abs(float(r["lr_lo"]) - lr_lo) > 1e-12 or
                int(r["params"]) != w * w or int(r["mac_per_prediction"]) != (prep + 4) * w * w or
                json.loads(r["times_zero_based"]) != list(range(prep, prep + 4))):
            bad.append((w, r["seed"], "protocol/accounting"))
        for key in ("raw_test_token_acc", "ema099_test_token_acc", "raw_test_bpc", "ema099_test_bpc"):
            if not np.isfinite(float(r[key])):
                bad.append((w, r["seed"], key))
    out.append((f"{tag}: protocol/accounting/finite metrics", not bad))
    bad = []
    for w in WIDTHS:
        rs = [r for r in rows if int(r["width"]) == w]
        st = s["summary"][str(w)]
        if len(rs) != 3 or st["n"] != 3:
            bad.append((w, "n"))
            continue
        for tagw in ("raw", "ema099"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc"):
                vals = [float(r[f"{tagw}_{metric}"]) for r in rs]
                if (abs(st[f"{tagw}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                        abs(st[f"{tagw}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                        abs(st[f"{tagw}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                    bad.append((w, tagw, metric))
            if st[f"{tagw}_min_test_bpc"] > min(float(r[f"{tagw}_test_bpc"]) for r in rs) + 1e-12 or \
               st[f"{tagw}_max_test_bpc"] < max(float(r[f"{tagw}_test_bpc"]) for r in rs) - 1e-12:
                bad.append((w, tagw, "minmax"))
        if st["ema_paired_wins_test_tok"] != sum(
                float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) for r in rs):
            bad.append((w, "ema_tok_wins"))
        if st["ema_paired_wins_test_bpc"] != sum(
                float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) for r in rs):
            bad.append((w, "ema_bpc_wins"))
    out.append((f"{tag}: summary matches runs.csv", not bad))
    out.append((f"{tag}: curves 12x11 finite",
                len(curves) == 12 and all(len(c["curve"]) == 11 and
                                           all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                           for c in curves)))
    return out, rows, s


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    eq = json.loads((HERE / "core_equivalence.json").read_text(encoding="utf-8"))
    checks.append(("torch ARC backend equivalence to arc.core passes all tolerances (~1e-15)",
                   eq["pass"] and eq["forward_max_abs_diff"] <= 1e-12 and
                   eq["mse_grad_max_abs_diff"] <= 1e-10 and
                   eq["nll_grad_max_abs_diff"] <= 1e-10))
    base = json.loads((HERE / "language_baselines_ctx8.json").read_text(encoding="utf-8"))
    checks.append(("context8 data baseline metadata and values",
                   base["vocab"] == 16 and base["context"] == 8 and base["bits"] == 4 and
                   base["n_eval"] == 8192 and
                   base["context8_majority_matched_320k_seed1"]["n_train_windows_used"] == 320000 and
                   0.35 < base["context8_majority_matched_320k_seed1"]["test_eval"]["token_acc"] < 0.41 and
                   0.24 < base["unigram"]["test_eval"]["token_acc"] < 0.27))
    arc_rows = {}
    arc_sum = {}
    for tag, spec in ARC_ARMS.items():
        c, rows, s = check_arc_arm(tag, spec)
        checks.extend(c)
        arc_rows[tag] = rows
        arc_sum[tag] = s
    # Preserved negative: untuned fixed lr3e-3 collapses at wide widths.
    untuned = json.loads((HERE / "arc_ctx8_prep4_untuned_lr3e3_summary.json").read_text(encoding="utf-8"))
    checks.append(("untuned fixed lr3e-3 wide-width collapse preserved (N256/N512 raw token <0.25; tuned >0.40)",
                   untuned["summary"]["256"]["raw_test_token_acc_mean"] < 0.25 and
                   untuned["summary"]["512"]["raw_test_token_acc_mean"] < 0.25 and
                   arc_sum["ctx8_prep4"]["summary"]["256"]["raw_test_token_acc_mean"] > 0.40 and
                   arc_sum["ctx8_prep4"]["summary"]["512"]["raw_test_token_acc_mean"] > 0.40))

    # Transformer final.
    trows = list(csv.DictReader((HERE / "arc_ctx8_tf_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_ctx8_tf_summary.json").read_text(encoding="utf-8"))
    tcur = json.loads((HERE / "arc_ctx8_tf_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF context8 rows 5 models * 3 seeds = 15", len(trows) == 15))
    checks.append(("TF context8 matrix complete",
                   {(r["model"], int(r["seed"])) for r in trows}
                   == {(m, sd) for m in TF_MODELS for sd in SEEDS}))
    bad = []
    for r in trows:
        p, mac, _ = TF_MODELS[r["model"]]
        if int(r["params"]) != p or int(r["mac_per_prediction"]) != mac or \
           int(r["updates"]) != 10000 or int(r["batch"]) != 32:
            bad.append((r["model"], r["seed"], "protocol/accounting"))
        for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
            if not np.isfinite(float(r[key])):
                bad.append((r["model"], r["seed"], key))
    checks.append(("TF protocol/accounting/finite metrics", not bad))
    bad = []
    for m in TF_MODELS:
        rs = [r for r in trows if r["model"] == m]
        st = ts["summary"][m]
        if len(rs) != 3:
            bad.append((m, "n"))
            continue
        for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_ce"):
            vals = [float(r[metric]) for r in rs]
            if (abs(st[f"{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                    abs(st[f"{metric}_median"] - float(np.median(vals))) > 1e-12 or
                    abs(st[f"{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                bad.append((m, metric))
    checks.append(("TF summary matches runs.csv", not bad))
    checks.append(("TF curves 15x6 finite (checkpoints every 2000 updates)",
                   len(tcur) == 15 and all(len(c["curve"]) == 6 and
                                            all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                            for c in tcur)))
    bad = []
    for w in WIDTHS:
        ap, am = w * w, 8 * w * w
        tp, tm, _ = TF_MODELS[f"TF_match_N{w}"]
        if abs(tp / ap - 1.0) > 0.01 or abs(tm / am - 1.0) > 0.03:
            bad.append((w, tp / ap, tm / am))
    checks.append(("matched TF configs params within 1%, MAC within 3% at all four widths", not bad))
    sp, sm, _ = TF_MODELS["TF_strong_d128L4"]
    checks.append(("strong d128L4 ~3.05x ARC N512 params/MAC",
                   abs(sp / (512 * 512) - 3.05) < 0.05 and abs(sm / (8 * 512 * 512) - 3.04) < 0.05))

    # ARC result-level checks.
    main_s = arc_sum["ctx8_prep4"]["summary"]
    checks.append(("context8 prep4 width scaling: raw test token monotonically increases and BPC decreases N64<N128<N256<N512",
                   all(main_s[str(WIDTHS[i])]["raw_test_token_acc_mean"] <
                       main_s[str(WIDTHS[i + 1])]["raw_test_token_acc_mean"] and
                       main_s[str(WIDTHS[i])]["raw_test_bpc_mean"] >
                       main_s[str(WIDTHS[i + 1])]["raw_test_bpc_mean"]
                       for i in range(3))))
    prep0_s = arc_sum["ctx8_prep0"]["summary"]
    checks.append(("horizon/prep effect: prep4 beats prep0 by >10 token-accuracy points and >0.12 BPC at all four widths",
                   all(main_s[str(w)]["raw_test_token_acc_mean"] >
                       prep0_s[str(w)]["raw_test_token_acc_mean"] + 0.10 and
                       main_s[str(w)]["raw_test_bpc_mean"] <
                       prep0_s[str(w)]["raw_test_bpc_mean"] - 0.12 for w in WIDTHS)))
    cur_s = arc_sum["ctx8_curric"]["summary"]
    checks.append(("context-truncation curriculum gives no benefit: raw token lower than prep4 at all widths (negative preserved)",
                   all(cur_s[str(w)]["raw_test_token_acc_mean"] <
                       main_s[str(w)]["raw_test_token_acc_mean"] for w in WIDTHS)))
    checks.append(("EMA lowers mean test BPC at all widths with >=2/3 paired BPC wins; token accuracy only slightly improved",
                   all(main_s[str(w)]["ema099_test_bpc_mean"] < main_s[str(w)]["raw_test_bpc_mean"] and
                       main_s[str(w)]["ema_paired_wins_test_bpc"] >= 2 for w in WIDTHS) and
                   [main_s[str(w)]["ema_paired_wins_test_tok"] for w in WIDTHS] == [1, 2, 1, 3]))
    probe = json.loads((HERE / "lr_probe_summary.json").read_text(encoding="utf-8"))
    checks.append(("width-dependent LR probe selection matches final tuned lr map",
                   all(abs(probe["selected_lr_hi"][str(w)] - LR_MAP[str(w)][0]) < 1e-12 and
                       abs(probe["selected_lr_lo"][str(w)] - LR_MAP[str(w)][1]) < 1e-12 for w in WIDTHS)))
    # TF LR probe selection.
    tf_lr = {
        "TF_match_N64": (3e-3, 3e-4), "TF_match_N128": (3e-3, 3e-4),
        "TF_match_N256": (3e-3, 3e-4), "TF_match_N512": (1e-3, 1e-4),
        "TF_strong_d128L4": (5e-4, 5e-5),
    }
    tprobe = json.loads((HERE / "tf_lr_probe_summary.json").read_text(encoding="utf-8"))
    checks.append(("TF LR probe selection matches final lr map and tf summary lr fields",
                   all(abs(tprobe["selected_lr_hi"][m] - tf_lr[m][0]) < 1e-12 and
                       abs(tprobe["selected_lr_lo"][m] - tf_lr[m][1]) < 1e-12 and
                       abs(ts["summary"][m]["lr_hi"] - tf_lr[m][0]) < 1e-12 and
                       abs(ts["summary"][m]["lr_lo"] - tf_lr[m][1]) < 1e-12 for m in TF_MODELS)))

    # TF vs ARC result checks.
    for w in WIDTHS:
        a = arc_sum["ctx8_prep4"]["summary"][str(w)]
        b = ts["summary"][f"TF_match_N{w}"]
        checks.append((f"matched GPT Transformer beats ARC N{w} on test token acc by >5 points and BPC by >0.5",
                       b["test_token_acc_mean"] > a["raw_test_token_acc_mean"] + 0.05 and
                       b["test_token_acc_mean"] > a["ema099_test_token_acc_mean"] and
                       b["test_bpc_mean"] < a["raw_test_bpc_mean"] - 0.5))
    checks.append(("all matched GPT TFs beat matched-320k context8 majority baseline (0.382 token acc)",
                   all(ts["summary"][f"TF_match_N{w}"]["test_token_acc_mean"] >
                       base["context8_majority_matched_320k_seed1"]["test_eval"]["token_acc"]
                       for w in WIDTHS)))
    checks.append(("ARC N256/N512 prep4 exceed matched-320k context8 majority baseline while N64 is below it",
                   arc_sum["ctx8_prep4"]["summary"]["256"]["raw_test_token_acc_mean"] >
                   base["context8_majority_matched_320k_seed1"]["test_eval"]["token_acc"] and
                   arc_sum["ctx8_prep4"]["summary"]["512"]["raw_test_token_acc_mean"] >
                   base["context8_majority_matched_320k_seed1"]["test_eval"]["token_acc"] and
                   arc_sum["ctx8_prep4"]["summary"]["64"]["raw_test_token_acc_mean"] <
                   base["context8_majority_matched_320k_seed1"]["test_eval"]["token_acc"]))

    # Speed bench structure/ratios; direction reported after JSON exists.
    sp = json.loads((HERE / "speed_bench_ctx8.json").read_text(encoding="utf-8"))
    checks.append(("speed bench rows: ARC 4 widths*3 seeds*2 batches=24, TF 5 models*3*2=30",
                   len(sp["arc"]) == 24 and len(sp["transformer"]) == 30 and
                   all(r["e2e_ms_median"] > 0 for r in sp["arc"] + sp["transformer"])))
    bad = []
    for pair in sp["pairs"]:
        expected = pair["tf_speedup_vs_arc"]
        calc = pair["arc_ms_median_seeds"] / pair["tf_ms_median_seeds"]
        if abs(expected - calc) > 1e-12 or abs(pair["arc_speedup_vs_tf"] * expected - 1.0) > 1e-9:
            bad.append((pair["batch"], pair["arc"], pair["tf"]))
    checks.append(("speed bench ratios recompute exactly (10 pairs over batch1/512)", len(sp["pairs"]) == 10 and not bad))
    checks.append(("GPU speed: Transformer is faster than ARC in every pair (all 10 pairs, 1.16x-2.94x); no ARC speed advantage",
                   all(p["tf_speedup_vs_arc"] > 1.0 for p in sp["pairs"]) and
                   min(p["tf_speedup_vs_arc"] for p in sp["pairs"]) > 1.1 and
                   max(p["tf_speedup_vs_arc"] for p in sp["pairs"]) > 2.5))

    # Result-level checks appended below.
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for tag in ARC_ARMS:
        print(tag, {w: (round(arc_sum[tag]["summary"][str(w)]["raw_test_token_acc_mean"], 4),
                        round(arc_sum[tag]["summary"][str(w)]["raw_test_bpc_mean"], 4),
                        arc_sum[tag]["summary"][str(w)]["ema_paired_wins_test_bpc"])
                    for w in WIDTHS})
    for m in TF_MODELS:
        print(m, round(ts["summary"][m]["test_token_acc_mean"], 4),
              round(ts["summary"][m]["test_bpc_mean"], 4))


if __name__ == "__main__":
    main()
