"""Memory-budget sweep for the derived hybrid + nonparametric context8 decoder.

Fixes three saved hybrid checkpoints and sweeps a cap M on the number of
retained train contexts (highest-support contexts first). For each budget it
reports:
  - fixed prior blend hyperparameters (alpha0.9,k4,m1), chosen on the full
    table's previous validation run, and
  - validation-BPC-selected hyperparameters from the same 343-point grid used
    by eval_context_memory_decoder.py.
Memory storage is reported as M*(8-byte key + 16*4-byte int32 counts)=72*M
bytes. This is a derived memory-augmented model, NOT Original ARC. Selection
uses validation only; test is reported once per budget and never selected.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from eval_context_memory_decoder import (  # noqa: E402
    build_counts, lookup, metrics, model_logits, softmax,
)

BUDGETS = [1024, 4096, 16384, 65536, 262144, 524288, None]
ALPHAS = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
KS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)
MS = (0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)


def subset_memory(mem, cap):
    n = len(mem["uniq"])
    if cap is None or cap >= n:
        idx = np.arange(n)
    else:
        # Highest train support first; deterministic tie break by key.
        order = np.lexsort((mem["uniq"], -mem["support"]))
        idx = np.sort(order[:cap])
    return {
        "uniq": mem["uniq"][idx],
        "counts": mem["counts"][idx],
        "support": mem["support"][idx],
    }


def blend_from_parts(p_model, counts, support, alpha, k, m, unigram):
    p_emp = (counts + m * unigram[None, :]) / (support[:, None] + m)
    w = alpha * support / (support + k)
    return (1.0 - w[:, None]) * p_model + w[:, None] * p_emp


def evaluate_budget(mem, lv, lt, yv, yt, xv, xt, cap):
    sub = subset_memory(mem, cap)
    cv, sv, seenv = lookup(sub, xv)
    ct, st, seent = lookup(sub, xt)
    pv_model = softmax(lv)
    pt_model = softmax(lt)
    rows = {"cap": int(len(sub["uniq"])),
            "storage_bytes_estimate": int(len(sub["uniq"]) * 72),
            "hit_fraction_val": float(seenv.mean()),
            "hit_fraction_test": float(seent.mean()),
            "support_mean_val_hit": float(sv[seenv].mean()) if seenv.any() else 0.0,
            "support_mean_test_hit": float(st[seent].mean()) if seent.any() else 0.0}
    fixed = (0.9, 4.0, 1.0)
    a, k, m = fixed
    pv = blend_from_parts(pv_model, cv, sv, a, k, m, mem["unigram"])
    pt = blend_from_parts(pt_model, ct, st, a, k, m, mem["unigram"])
    rows["fixed_prior"] = {"alpha": a, "k": k, "m": m,
                           "val": metrics(pv, yv), "test": metrics(pt, yt)}
    # Validation-only selection on the same grid as eval_context_memory_decoder.
    best = None
    best_tok = None
    # Precompute p_emp for each m (independent of alpha,k).
    pempv = {m: (cv + m * mem["unigram"][None, :]) / (sv[:, None] + m) for m in MS}
    pempt = {m: (ct + m * mem["unigram"][None, :]) / (st[:, None] + m) for m in MS}
    for alpha in ALPHAS:
        for k in KS:
            wv = alpha * sv / (sv + k)
            wt = alpha * st / (st + k)
            for m in MS:
                pv = (1.0 - wv[:, None]) * pv_model + wv[:, None] * pempv[m]
                mv = metrics(pv, yv)
                if best is None or (mv["bpc"], -mv["token_acc"]) < (best[0]["bpc"], -best[0]["token_acc"]):
                    best = (mv, alpha, k, m)
                if best_tok is None or (mv["token_acc"], -mv["bpc"]) > (best_tok[0]["token_acc"], -best_tok[0]["bpc"]):
                    best_tok = (mv, alpha, k, m)
    def full_eval(sel):
        _, alpha, k, m = sel
        wv = alpha * sv / (sv + k)
        wt = alpha * st / (st + k)
        pv = (1.0 - wv[:, None]) * pv_model + wv[:, None] * pempv[m]
        pt = (1.0 - wt[:, None]) * pt_model + wt[:, None] * pempt[m]
        return {"alpha": alpha, "k": k, "m": m,
                "val": metrics(pv, yv), "test": metrics(pt, yt)}
    rows["selected_val_bpc"] = full_eval(best)
    rows["selected_val_token"] = full_eval(best_tok)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="next128", choices=("next128", "nextnext128"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoints", nargs="+", default=[
        "weights/hyb_next128_psarc_head_k6_w387_p16_s0.pt",
        "weights/hyb_next128_psarc_head_k6_w387_p16_s2_ema0995.pt",
        "weights/hyb_next128_psarc_head_k6_w387_p16_s3_ema0995.pt",
    ])
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if args.dataset == "next128":
        sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
        from tinystories_data_next128 import get_data  # noqa: E402
    else:
        sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_nextnext128_v1"))
        from tinystories_data_nextnext128 import get_data  # noqa: E402
    t0 = time.perf_counter()
    d = get_data()
    mem = build_counts(d)
    build_wall = mem["wall"]
    xv = d["val_eval"]["x_ids"]
    xt = d["test_eval"]["x_ids"]
    yv = d["val_eval"]["y_ids"].astype(np.int64)
    yt = d["test_eval"]["y_ids"].astype(np.int64)
    out = {
        "study": "sc_psarc_hybrid_memory_budget_sweep_v1",
        "dataset": args.dataset,
        "architecture": "derived hybrid + nonparametric context8 memory (NOT Original ARC)",
        "budgets_requested": BUDGETS,
        "memory": {
            "unique_contexts_train": int(len(mem["uniq"])),
            "storage_bytes_full_estimate": int(len(mem["uniq"]) * 72),
            "build_wall_seconds": float(build_wall),
            "train_windows": int(mem["n_train"]),
        },
        "selection_rule": "validation BPC minimum over 343-point grid per budget; test reported only",
        "results": {},
    }
    for cp in args.checkpoints:
        blob = torch.load(HERE / cp, map_location="cpu", weights_only=True)
        lv = model_logits(blob, xv, device)
        lt = model_logits(blob, xt, device)
        raw = {"val": metrics(softmax(lv), yv), "test": metrics(softmax(lt), yt)}
        key = Path(cp).name
        rows = []
        for cap in BUDGETS:
            r = evaluate_budget(mem, lv, lt, yv, yt, xv, xt, cap)
            r["requested_cap"] = cap
            rows.append(r)
        out["results"][key] = {
            "variant": blob.get("variant"), "seed": int(blob.get("seed", -1)),
            "weights": blob.get("weights", "raw"), "raw_model": raw, "budgets": rows,
        }
        print(key, json.dumps([{ "cap": r["cap"],
                                 "fixed_val_bpc": r["fixed_prior"]["val"]["bpc"],
                                 "fixed_test_bpc": r["fixed_prior"]["test"]["bpc"],
                                 "sel_val_bpc": r["selected_val_bpc"]["val"]["bpc"],
                                 "sel_test_bpc": r["selected_val_bpc"]["test"]["bpc"]}
                                for r in rows]), flush=True)
    out["total_wall_seconds"] = float(time.perf_counter() - t0)
    (HERE / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
