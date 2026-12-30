"""Checks for quasi-language ARC vs Transformer pilot + CPU speed bench."""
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
MODELS = ("TF_match_N64", "TF_match_N128", "TF_match_N256", "TF_strong_d64L4")
TF_PM = {
    "TF_match_N64": (4386, 16000),
    "TF_match_N128": (17188, 65664),
    "TF_match_N256": (65968, 258048),
    "TF_strong_d64L4": (202384, 798720),
}
SEEDS_ARC = (0, 1, 2)
WIDTHS = (64, 128, 256)


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_summary(rows, summary, widths, seeds, row_prefix, label):
    bad = []
    for w in widths:
        rs = [r for r in rows if int(r["width"]) == w]
        st = summary[str(w)]
        if len(rs) != len(seeds) or st["n"] != len(seeds):
            bad.append((label, w, "n"))
            continue
        for tag in ("raw", "ema099"):
            for metric in ("val_token_acc", "test_token_acc", "val_bpc", "test_bpc", "test_bit_mse"):
                vals = [float(r[f"{tag}_{metric}"]) for r in rs]
                if (abs(st[f"{tag}_{metric}_mean"] - float(np.mean(vals))) > 1e-12 or
                        abs(st[f"{tag}_{metric}_median"] - float(np.median(vals))) > 1e-12 or
                        abs(st[f"{tag}_{metric}_std"] - float(np.std(vals, ddof=1))) > 1e-12):
                    bad.append((label, w, tag, metric))
        if st["ema_paired_wins_test_tok"] != sum(
                float(r["ema099_test_token_acc"]) > float(r["raw_test_token_acc"]) for r in rs):
            bad.append((label, w, "ema_tok_wins"))
        if st["ema_paired_wins_test_bpc"] != sum(
                float(r["ema099_test_bpc"]) < float(r["raw_test_bpc"]) for r in rs):
            bad.append((label, w, "ema_bpc_wins"))
    return bad


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    base = json.loads((HERE / "language_baselines.json").read_text(encoding="utf-8"))
    checks.append(("language data metadata vocab16/context4/n_eval8192/top15+unk",
                   base["vocab"] == 16 and base["context"] == 4 and base["bits"] == 4 and
                   base["n_eval"] == 8192 and len(base["top_chars"]) == 15 and
                   base["sizes"]["train_chars"] == 1003856))
    checks.append(("matched-192k context4 majority baseline recorded on exactly 192000 windows",
                   base["context4_majority_matched_192k_seed0"]["n_train_windows_used"] == 192000 and
                   base["context4_majority_matched_192k_seed0"]["test_eval"]["token_acc"] > 0.49 and
                   base["unigram"]["test_eval"]["token_acc"] < 0.27))

    # ARC 6000 runs.
    rows = list(csv.DictReader((HERE / "arc_arc_lang_v1_runs.csv").open(encoding="utf-8")))
    s = json.loads((HERE / "arc_arc_lang_v1_summary.json").read_text(encoding="utf-8"))
    curves = json.loads((HERE / "arc_arc_lang_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC language 6000 rows 3*3=9", len(rows) == 9))
    checks.append(("ARC language 6000 matrix complete",
                   {(int(r["width"]), int(r["seed"])) for r in rows}
                   == {(w, sd) for w in WIDTHS for sd in SEEDS_ARC}))
    bad = []
    for r in rows:
        w = int(r["width"])
        if (int(r["updates"]) != 6000 or r["objective"] != "nll" or
                int(r["params"]) != w * w or int(r["mac_per_prediction"]) != 4 * w * w):
            bad.append((w, r["seed"], "protocol"))
        for key in ("raw_test_token_acc", "ema099_test_token_acc", "raw_test_bpc", "ema099_test_bpc"):
            if not np.isfinite(float(r[key])):
                bad.append((w, r["seed"], key))
    checks.append(("ARC language 6000 protocol/accounting/finite metrics", not bad))
    checks.append(("ARC language 6000 summary matches runs.csv",
                   not check_summary(rows, s["summary"], WIDTHS, SEEDS_ARC, "ARC", "ARC6000")))
    checks.append(("ARC language 6000 curves 9x7 finite",
                   len(curves) == 9 and all(len(c["curve"]) == 7 and
                                              all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                              for c in curves)))

    # ARC 20000 longer-training runs.
    rows20 = list(csv.DictReader((HERE / "arc_arc_lang_20k_v1_runs.csv").open(encoding="utf-8")))
    s20 = json.loads((HERE / "arc_arc_lang_20k_v1_summary.json").read_text(encoding="utf-8"))
    curves20 = json.loads((HERE / "arc_arc_lang_20k_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("ARC language 20k rows 2*3=6", len(rows20) == 6))
    checks.append(("ARC language 20k matrix complete",
                   {(int(r["width"]), int(r["seed"])) for r in rows20}
                   == {(w, sd) for w in (64, 128) for sd in SEEDS_ARC}))
    checks.append(("ARC language 20k updates=20000 protocol/accounting",
                   all(int(r["updates"]) == 20000 and int(r["params"]) == int(r["width"]) ** 2 and
                       int(r["mac_per_prediction"]) == 4 * int(r["width"]) ** 2 for r in rows20)))
    checks.append(("ARC language 20k summary matches runs.csv",
                   not check_summary(rows20, s20["summary"], (64, 128), SEEDS_ARC, "ARC20k", "ARC20k")))
    checks.append(("ARC language 20k curves 6x11 finite",
                   len(curves20) == 6 and all(len(c["curve"]) == 11 and
                                               all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                               for c in curves20)))

    # Transformer runs.
    trows = list(csv.DictReader((HERE / "arc_tf_lang_v1_runs.csv").open(encoding="utf-8")))
    ts = json.loads((HERE / "arc_tf_lang_v1_summary.json").read_text(encoding="utf-8"))
    tcur = json.loads((HERE / "arc_tf_lang_v1_curves.json").read_text(encoding="utf-8"))
    checks.append(("TF language rows 4 models * 3 seeds = 12", len(trows) == 12))
    checks.append(("TF language matrix complete",
                   {(r["model"], int(r["seed"])) for r in trows}
                   == {(m, sd) for m in MODELS for sd in SEEDS_ARC}))
    bad = []
    for r in trows:
        p, mac = TF_PM[r["model"]]
        if (int(r["params"]) != p or int(r["mac_per_prediction"]) != mac or
                int(r["updates"]) != 6000 or int(r["batch"]) != 32):
            bad.append((r["model"], r["seed"], "protocol/accounting"))
        for key in ("test_token_acc", "test_bpc", "val_token_acc", "val_bpc"):
            if not np.isfinite(float(r[key])):
                bad.append((r["model"], r["seed"], key))
    checks.append(("TF language protocol/accounting/finite metrics", not bad))
    bad = []
    for m in MODELS:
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
    checks.append(("TF language summary matches runs.csv", not bad))
    checks.append(("TF language curves 12x7 finite",
                   len(tcur) == 12 and all(len(c["curve"]) == 7 and
                                            all(np.isfinite(v[1]) and np.isfinite(v[2]) for v in c["curve"])
                                            for c in tcur)))

    # Budget matching.
    bad = []
    for w in WIDTHS:
        a_p, a_m = w * w, 4 * w * w
        m = f"TF_match_N{w}"
        t_p, t_m = TF_PM[m]
        if abs(t_p / a_p - 1.0) > 0.08 or abs(t_m / a_m - 1.0) > 0.03:
            bad.append((w, t_p, a_p, t_m, a_m))
    checks.append(("matched TF configs: params within 8%, MAC within 3%, same updates/batch", not bad))
    checks.append(("strong reference explicitly non-matched: 202384 params / 798720 MAC (~3.1x ARC N256)",
                   TF_PM["TF_strong_d64L4"] == (202384, 798720)))

    # Result-level checks.
    for w in WIDTHS:
        arc_raw = [float(r["raw_test_token_acc"]) for r in rows if int(r["width"]) == w]
        arc_ema = [float(r["ema099_test_token_acc"]) for r in rows if int(r["width"]) == w]
        arc_bpc = [float(r["raw_test_bpc"]) for r in rows if int(r["width"]) == w]
        tf = ts["summary"][f"TF_match_N{w}"]
        checks.append((f"TF_match_N{w} clearly beats ARC N{w} on test token accuracy (all TF seeds > all ARC raw/ema seeds)",
                       min(float(r["test_token_acc"]) for r in trows if r["model"] == f"TF_match_N{w}") >
                       max(arc_raw + arc_ema) and tf["test_token_acc_mean"] > float(np.mean(arc_raw))))
        checks.append((f"TF_match_N{w} test BPC below ARC N{w} by >0.8 bpc",
                       max(arc_bpc) > tf["test_bpc_mean"] + 0.8))
    unigram = base["unigram"]["test_eval"]
    checks.append(("ARC NLL bpc beats smoothed unigram bpc at all 3 widths, but token accuracy only slightly/tracks unigram",
                   all(s["summary"][str(w)]["raw_test_bpc_mean"] < unigram["bpc_smoothed_unigram"] for w in WIDTHS) and
                   s["summary"]["64"]["raw_test_token_acc_mean"] > unigram["token_acc"] and
                   s["summary"]["128"]["raw_test_token_acc_mean"] < unigram["token_acc"] + 0.01 and
                   s["summary"]["256"]["raw_test_token_acc_mean"] < unigram["token_acc"] + 0.01))
    checks.append(("context4 majority baseline (matched 192k windows) beats all matched TFs on test token acc (0.503 vs <=0.472)",
                   all(ts["summary"][f"TF_match_N{w}"]["test_token_acc_mean"] <
                       base["context4_majority_matched_192k_seed0"]["test_eval"]["token_acc"]
                       for w in WIDTHS)))
    checks.append(("strong d64L4 same-step reference does not beat matched TF_N256 (larger model same 6000 updates is worse: optimization/data bound)",
                   ts["summary"]["TF_strong_d64L4"]["test_token_acc_mean"] <
                   ts["summary"]["TF_match_N256"]["test_token_acc_mean"] and
                   ts["summary"]["TF_strong_d64L4"]["test_bpc_mean"] >
                   ts["summary"]["TF_match_N256"]["test_bpc_mean"]))
    checks.append(("EMA improves mean BPC and wins 3/3 paired seeds at all 3 widths; token accuracy not uniformly improved",
                   all(s["summary"][str(w)]["ema099_test_bpc_mean"] <
                       s["summary"][str(w)]["raw_test_bpc_mean"] and
                       s["summary"][str(w)]["ema_paired_wins_test_bpc"] == 3
                       for w in WIDTHS) and
                   [s["summary"][str(w)]["ema_paired_wins_test_tok"] for w in WIDTHS] == [0, 2, 1]))
    checks.append(("20k ARC improves over 6k ARC on token acc and bpc at both widths, but still far below matched TF",
                   all(s20["summary"][str(w)]["raw_test_token_acc_mean"] >
                       s["summary"][str(w)]["raw_test_token_acc_mean"] and
                       s20["summary"][str(w)]["raw_test_bpc_mean"] <
                       s["summary"][str(w)]["raw_test_bpc_mean"] and
                       s20["summary"][str(w)]["raw_test_token_acc_mean"] <
                       ts["summary"][f"TF_match_N{w}"]["test_token_acc_mean"] - 0.14
                       for w in (64, 128))))

    # Speed bench checks.
    sp = json.loads((HERE / "speed_bench.json").read_text(encoding="utf-8"))
    checks.append(("speed bench contains 3 ARC widths x3 seeds + 4 TF models x3 seeds, batch512",
                   len(sp["arc"]) == 9 and len(sp["transformer"]) == 12 and
                   all(r["batch"] == 512 and r["threads"] == 1 and r["dtype"] == "float32"
                       and r["e2e_ms_per_batch_median"] > 0 for r in sp["arc"] + sp["transformer"])))
    bad = []
    for pair in sp["pairs"]:
        if abs(pair["tf_speedup_vs_arc"] -
               pair["arc_e2e_ms_batch_median_over_seeds"] / pair["tf_e2e_ms_batch_median_over_seeds"]) > 1e-12:
            bad.append((pair["arc"], pair["tf"], "ratio"))
    checks.append(("speed bench speedup ratios recompute exactly", not bad))
    checks.append(("CPU speed is mixed: TF faster 1.03x/1.19x at matched N64/N128, ARC faster 1.16x at matched N256; strong TF slower than ARC N256",
                   sp["pairs"][0]["tf_speedup_vs_arc"] > 1.0 and
                   sp["pairs"][1]["tf_speedup_vs_arc"] > 1.0 and
                   sp["pairs"][2]["arc_speedup_vs_tf"] > 1.0 and
                   sp["pairs"][3]["arc_speedup_vs_tf"] > 1.0))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad
    for w in WIDTHS:
        print(f"ARC N{w}: raw tok={s['summary'][str(w)]['raw_test_token_acc_mean']:.4f} "
              f"bpc={s['summary'][str(w)]['raw_test_bpc_mean']:.4f} ema_bpc={s['summary'][str(w)]['ema099_test_bpc_mean']:.4f} | "
              f"TF tok={ts['summary'][f'TF_match_N{w}']['test_token_acc_mean']:.4f} "
              f"bpc={ts['summary'][f'TF_match_N{w}']['test_bpc_mean']:.4f}")
    print(f"strong TF tok={ts['summary']['TF_strong_d64L4']['test_token_acc_mean']:.4f} "
          f"bpc={ts['summary']['TF_strong_d64L4']['test_bpc_mean']:.4f}; "
          f"unigram tok={unigram['token_acc']:.4f} bpc={unigram['bpc_smoothed_unigram']:.4f}; "
          f"context4-majority tok={base['context4_majority_matched_192k_seed0']['test_eval']['token_acc']:.4f}")


if __name__ == "__main__":
    main()
