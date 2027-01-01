"""Error/token diagnostics for a saved derived PS-ARC or hybrid next128 checkpoint.

Not Original ARC. Loads a checkpoint saved by run_psarc_next128.py or
run_psarc_hybrid.py, evaluates token/BPC, and compares against train
context8-majority with breakdown by context support (seen/unseen, train count
bins), true-token accuracy/NLL and top confusions. Writes a JSON report only;
no training.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
sys.path.insert(0, str(ROOT / "research" / "sc_psarc_hybrid_next128_v1"))
from tinystories_data_next128 import CTX, VOCAB, codebook, get_data  # noqa: E402
from run_psarc_next128 import PSARC, SIGMA2  # noqa: E402
from run_psarc_hybrid import HybridARC  # noqa: E402


def context_majority(xtr, ytr, xev, yev):
    """Return per-eval context seen flag, support count, majority prediction."""
    ktr = np.zeros(len(ytr), dtype=np.int64)
    kev = np.zeros(len(yev), dtype=np.int64)
    for j in range(CTX):
        ktr = ktr * VOCAB + xtr[:, j].astype(np.int64)
        kev = kev * VOCAB + xev[:, j].astype(np.int64)
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    mode = int(np.argmax(counts))
    order = np.lexsort((ytr, ktr))
    ks, ys = ktr[order], ytr[order]
    uniq, starts = np.unique(ks, return_index=True)
    ends = np.r_[starts[1:], len(ks)]
    pred_uniq = np.zeros(len(uniq), dtype=np.int64)
    count_uniq = np.zeros(len(uniq), dtype=np.int64)
    for idx, (s, e) in enumerate(zip(starts, ends)):
        pred_uniq[idx] = int(np.argmax(np.bincount(ys[s:e], minlength=VOCAB)))
        count_uniq[idx] = int(e - s)
    pos = np.searchsorted(uniq, kev)
    valid = pos < len(uniq)
    seen = np.zeros(len(kev), dtype=bool)
    seen[valid] = uniq[pos[valid]] == kev[valid]
    pred = np.full(len(kev), mode, dtype=np.int64)
    support = np.zeros(len(kev), dtype=np.int64)
    pred[seen] = pred_uniq[pos[seen]]
    support[seen] = count_uniq[pos[seen]]
    return seen, support, pred


def summarize_mask(mask, model_pred, model_ce, y, maj_pred, support):
    n = int(mask.sum())
    if n == 0:
        return None
    yv = y[mask]
    return {
        "n": n,
        "fraction": n / len(y),
        "model_token_acc": float(np.mean(model_pred[mask] == yv)),
        "model_bpc": float(np.mean(model_ce[mask]) / math.log(2.0)),
        "context_majority_token_acc": float(np.mean(maj_pred[mask] == yv)),
        "majority_correct_model_wrong": int(np.sum((model_pred[mask] != yv) & (maj_pred[mask] == yv))),
        "model_correct_majority_wrong": int(np.sum((model_pred[mask] == yv) & (maj_pred[mask] != yv))),
        "support_mean": float(np.mean(support[mask])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", choices=["test_eval", "val_eval"], default="test_eval")
    ap.add_argument("--out", default="diagnostics.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    blob = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = blob["cfg"]
    init = str(blob.get("init", "orth"))
    inject_scale = float(blob.get("inject_scale", 7.0))
    is_hybrid = "learn_head" in cfg
    if is_hybrid:
        model = HybridARC(cfg, int(blob.get("seed", 0)) + 9000, device,
                          init=init, inject_scale=inject_scale)
        learned_head = bool(cfg["learn_head"])
    else:
        prep = int(blob.get("prep", cfg.get("prep", 4)))
        model = PSARC(cfg["width"], cfg["cycle"], int(blob.get("seed", 0)) + 9000,
                      device, init=init, inject_scale=inject_scale, prep=prep)
        learned_head = False
    model.load_state_dict(blob["state_dict"])
    model.eval()
    d = get_data()
    ev = d[args.split]
    y = ev["y_ids"].astype(np.int64)
    y_t = torch.from_numpy(y).to(device)
    model.eval()
    with torch.no_grad():
        if is_hybrid:
            outs = []
            for s in range(0, len(y), 512):
                xb = torch.from_numpy(ev["x_ids"][s:s + 512].astype(np.int64)).to(device)
                outs.append(model(xb))
            allout = torch.cat(outs, 0)
            ce_all = F.cross_entropy(allout, y_t, reduction="none")
            pred_t = allout.argmax(1)
        else:
            outs, _ = [], None
            for s in range(0, len(y), 512):
                xb = torch.from_numpy(ev["x_ids"][s:s + 512].astype(np.int64)).to(device)
                outs.append(model(xb))
            out = torch.cat(outs, 0)
            codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
            d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
            logits = -d2 / (2.0 * SIGMA2)
            ce_all = F.cross_entropy(logits, y_t, reduction="none")
            pred_t = logits.argmax(1)
    ce_per = ce_all.cpu().numpy()
    pred = pred_t.cpu().numpy()
    ce = float(np.mean(ce_per))
    tok = float(np.mean(pred == y))
    seen, support, maj_pred = context_majority(
        d["train"]["x_ids"], d["train"]["y_ids"].astype(np.int64),
        ev["x_ids"], y)
    report = {
        "checkpoint": Path(args.checkpoint).name,
        "variant": blob.get("variant"),
        "architecture": "hybrid" if is_hybrid else "psarc",
        "learned_head": learned_head,
        "config": {k: (int(v) if isinstance(v, (np.integer,)) else v)
                   for k, v in cfg.items()},
        "seed": int(blob.get("seed", -1)),
        "weights": blob.get("weights", "raw"), "split": args.split,
        "width": cfg["width"], "cycle": cfg["cycle"],
        "prep": cfg.get("prep", blob.get("prep", 4)),
        "params": int(sum(p.numel() for p in model.parameters())),
        "model": {"token_acc": tok, "bpc": ce / math.log(2.0), "ce_nats": ce},
        "context_majority": {
            "token_acc": float(np.mean(maj_pred == y)),
            "seen_fraction": float(np.mean(seen)),
            "seen_token_acc": float(np.mean(maj_pred[seen] == y[seen])) if seen.any() else None,
        },
        "breakdown": {
            "seen": summarize_mask(seen, pred, ce_per, y, maj_pred, support),
            "unseen": summarize_mask(~seen, pred, ce_per, y, maj_pred, support),
            "support_1": summarize_mask(seen & (support == 1), pred, ce_per, y, maj_pred, support),
            "support_2_3": summarize_mask(seen & (support >= 2) & (support <= 3), pred, ce_per, y, maj_pred, support),
            "support_4_10": summarize_mask(seen & (support >= 4) & (support <= 10), pred, ce_per, y, maj_pred, support),
            "support_11_plus": summarize_mask(seen & (support >= 11), pred, ce_per, y, maj_pred, support),
        },
        "model_agrees_majority": {
            "fraction": float(np.mean(pred == maj_pred)),
            "acc_when_agree": float(np.mean((pred == y)[pred == maj_pred])) if np.any(pred == maj_pred) else None,
            "acc_when_disagree": float(np.mean((pred == y)[pred != maj_pred])) if np.any(pred != maj_pred) else None,
            "majority_right_model_wrong": int(np.sum((pred != y) & (maj_pred == y))),
            "model_right_majority_wrong": int(np.sum((pred == y) & (maj_pred != y))),
        },
        "true_token": {},
        "top_confusions": [],
    }
    for t in range(VOCAB):
        m = y == t
        report["true_token"][str(t)] = {
            "n": int(m.sum()),
            "model_acc": float(np.mean(pred[m] == t)) if m.any() else None,
            "model_bpc": float(np.mean(ce_per[m]) / math.log(2.0)) if m.any() else None,
        }
    cm = np.zeros((VOCAB, VOCAB), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    flat = sorted(((int(cm[i, j]), i, j) for i in range(VOCAB) for j in range(VOCAB)
                   if i != j), reverse=True)
    report["top_confusions"] = [
        {"true": i, "pred": j, "count": c,
         "fraction_of_true": c / max(1, int((y == i).sum()))}
        for c, i, j in flat[:20]]
    out_path = HERE / args.out
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("true_token", "top_confusions")}, indent=2))


if __name__ == "__main__":
    main()
