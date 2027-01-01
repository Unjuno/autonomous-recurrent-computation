"""Evaluate a nonparametric context8 memory decoder blended with a saved hybrid.

Derived memory-augmented hybrid (NOT Original ARC). Builds exact empirical
counts P(next | context8) from the 20,971,520-window training slice, then blends
that table's smoothed predictive distribution with a trained hybrid checkpoint
logits using a support-dependent weight:
    p_emp = (count[c] + m * p_unigram) / (support[c] + m)
    alpha_s = alpha * support[c] / (support[c] + k)
    p_final = (1 - alpha_s) * p_model + alpha_s * p_emp
alpha/k/m are selected on validation BPC only; test is evaluated once for
the selected setting. No training/adaptation gradients; memory table size,
build wall time and lookup cost are reported separately from dense params/MAC.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_psarc_hybrid import HybridARC  # noqa: E402

CTX = 8
VOCAB = 16


def keys_from_x(x):
    k = np.zeros(len(x), dtype=np.int64)
    for j in range(CTX):
        k = (k << 4) | x[:, j].astype(np.int64)
    return k


def build_counts(d):
    t0 = time.perf_counter()
    xtr = d["train"]["x_ids"]
    ytr = d["train"]["y_ids"].astype(np.int64)
    keys = keys_from_x(xtr)
    order = np.lexsort((ytr, keys))
    ks, ys = keys[order], ytr[order]
    uniq, starts = np.unique(ks, return_index=True)
    counts = np.zeros((len(uniq), VOCAB), dtype=np.int32)
    for c in range(VOCAB):
        counts[:, c] = np.add.reduceat((ys == c).astype(np.int32), starts)
    support = counts.sum(1)
    unigram = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    unigram /= unigram.sum()
    wall = time.perf_counter() - t0
    return {"uniq": uniq, "counts": counts, "support": support,
            "unigram": unigram, "wall": wall, "n_train": len(ytr)}


def lookup(mem, x):
    kev = keys_from_x(x)
    pos = np.searchsorted(mem["uniq"], kev)
    valid = pos < len(mem["uniq"])
    seen = np.zeros(len(kev), dtype=bool)
    seen[valid] = mem["uniq"][pos[valid]] == kev[valid]
    counts = np.zeros((len(kev), VOCAB), dtype=np.float64)
    support = np.zeros(len(kev), dtype=np.float64)
    counts[seen] = mem["counts"][pos[seen]]
    support[seen] = mem["support"][pos[seen]]
    return counts, support, seen


def model_logits(blob, x, device):
    cfg = blob["cfg"]
    net = HybridARC(cfg, int(blob.get("seed", 0)) + 9000, device,
                    init=str(blob.get("init", "orth")),
                    inject_scale=float(blob.get("inject_scale", 7.0))).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(x), 512):
            xb = torch.from_numpy(x[s:s + 512].astype(np.int64)).to(device)
            outs.append(net(xb).detach().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float64)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics(p, y):
    pc = np.clip(p[np.arange(len(y)), y], 1e-300, 1.0)
    return {"token_acc": float(np.mean(p.argmax(1) == y)),
            "bpc": float(-np.mean(np.log2(pc)))}


def blend(logits_model, counts, support, seen, alpha, k, m, unigram):
    p_model = softmax(logits_model)
    p_emp = (counts + m * unigram[None, :]) / (support[:, None] + m)
    w = alpha * support / (support + k)
    p = (1.0 - w[:, None]) * p_model + w[:, None] * p_emp
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="next128",
                    choices=("next128", "nextnext128"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    if args.dataset == "next128":
        sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
        from tinystories_data_next128 import CTX, VOCAB, get_data  # noqa: E402
    else:
        sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_nextnext128_v1"))
        from tinystories_data_nextnext128 import CTX, VOCAB, get_data  # noqa: E402
    d = get_data()
    t_load = time.perf_counter()
    mem = build_counts(d)
    build_wall = mem["wall"]
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    yv = d["val_eval"]["y_ids"].astype(np.int64)
    yt = d["test_eval"]["y_ids"].astype(np.int64)
    lv = model_logits(blob, d["val_eval"]["x_ids"], device)
    lt = model_logits(blob, d["test_eval"]["x_ids"], device)
    cv, sv, seenv = lookup(mem, d["val_eval"]["x_ids"])
    ct, st, seent = lookup(mem, d["test_eval"]["x_ids"])
    raw_val = metrics(softmax(lv), yv)
    raw_test = metrics(softmax(lt), yt)
    # Empirical-only smoothed decoder baseline on validation/test (same grid m,
    # selected by validation BPC; alpha=1,k=0 means p_emp everywhere).
    emp_grid = []
    for m in (0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0):
        pv = (cv + m * mem["unigram"][None, :]) / (sv[:, None] + m)
        pt = (ct + m * mem["unigram"][None, :]) / (st[:, None] + m)
        emp_grid.append({"m": m, "val": metrics(pv, yv), "test": metrics(pt, yt)})
    emp_best = min(emp_grid, key=lambda r: r["val"]["bpc"])
    grid = []
    alphas = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
    ks = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0)
    ms = (0.25, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0)
    for alpha in alphas:
        for k in ks:
            for m in ms:
                pv = blend(lv, cv, sv, seenv, alpha, k, m, mem["unigram"])
                mv = metrics(pv, yv)
                grid.append({"alpha": alpha, "k": k, "m": m, "val": mv})
    best_bpc = min(grid, key=lambda r: r["val"]["bpc"])
    best_tok = max(grid, key=lambda r: (r["val"]["token_acc"], -r["val"]["bpc"]))
    def eval_row(r):
        a, k, m = r["alpha"], r["k"], r["m"]
        pt = blend(lt, ct, st, seent, a, k, m, mem["unigram"])
        pv = blend(lv, cv, sv, seenv, a, k, m, mem["unigram"])
        return {"alpha": a, "k": k, "m": m,
                "val": metrics(pv, yv), "test": metrics(pt, yt)}
    sel = eval_row(best_bpc)
    alt = eval_row(best_tok)
    fixed_rows = [r for r in grid if r["alpha"] == 0.9 and r["k"] == 4.0 and r["m"] == 1.0]
    fixed_prior = eval_row(fixed_rows[0]) if fixed_rows else None
    report = {
        "study": "sc_psarc_hybrid_memory_decoder_v2",
        "dataset": args.dataset,
        "architecture": "derived hybrid + nonparametric context8 memory (NOT Original ARC)",
        "checkpoint": Path(args.checkpoint).name,
        "variant": blob.get("variant"), "seed": int(blob.get("seed", -1)),
        "weights": blob.get("weights", "raw"),
        "train_windows": int(mem["n_train"]),
        "memory": {
            "unique_contexts": int(len(mem["uniq"])),
            "table_values": int(mem["counts"].size),
            "key_count_bytes_estimate": int(mem["uniq"].nbytes + mem["counts"].nbytes),
            "support_mean_val": float(sv.mean()), "support_mean_test": float(st.mean()),
            "seen_fraction_val": float(seenv.mean()), "seen_fraction_test": float(seent.mean()),
            "build_wall_seconds": float(build_wall),
            "lookup": "sorted int64 context keys, O(8) key formation + binary search",
            "adaptation": "count histogram built once from train windows, no gradients",
        },
        "raw_model": {"val": raw_val, "test": raw_test},
        "empirical_smoothed_only": {"grid": emp_grid, "val_bpc_selected": emp_best},
        "grid": grid,
        "selected_val_bpc": sel,
        "selected_val_token": alt,
        "fixed_prior_alpha0.9_k4_m1": fixed_prior,
        "selection_rule": "val BPC minimum; val-token selection also reported but test not used",
        "total_wall_seconds": float(time.perf_counter() - t_load),
        "limits": "Derived memory-augmented decoder, not Original ARC; memory table is a nonparametric lookup over the dataset train split with substantial storage/lookup cost; selection only on validation; fresh local 20MiB/24MiB slice; single seed checkpoint.",
    }
    (HERE / args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "grid"}, indent=2))


if __name__ == "__main__":
    main()
