"""Pilot: token-state / time-evolved input on a discrete six-symbol reversal task.

Original ARC core W/phi/readout unchanged (width28, single dense W, fixed
piecewise-quadratic activation, fixed differential readout at coords12,13).
Task: input six symbols from alphabet A (6 fixed scalar codes in [-0.75,0.75]);
targets are the reversed six codes read consecutively at columns 6..11
(12-update horizon). Unique sequences: train4096/val512/test2048, batch32,
Adam lr1e-3 clip1, orthogonal QR init, 2000 updates, 4 seeds.

Arms (input-side IO placement only):
  oneshot:      h0[:6] = input codes (all six available at t=0; no re-input)
  time_coord0:  first 6 updates clamp coord0 to input token codes sequentially
  time_readout: first 6 updates clamp the readout differential pair (12,13)
                to r * token_code sequentially (input on output representation)
All arms have same W/phi/readout/params/MAC (same horizon12); outputs read at
the same columns 6..11. Derived input-IO pilot only; NOT Original ARC evidence.
"""
from __future__ import annotations
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import activation, adam_update, loss_grad, rollout, AdamState  # noqa: E402

WIDTH = 28
HORIZON = 12
INPUT_LEN = 6
OUT_TIMES = np.array([6, 7, 8, 9, 10, 11])  # columns => h7..h12
TRAIN, VAL, TEST = 4096, 512, 2048
BATCH = 32
UPDATES = 2000
LR = 0.001
CLIP = 1.0
CODES = np.array([-0.75, -0.45, -0.15, 0.15, 0.45, 0.75])
ARMS = ("oneshot", "time_coord0", "time_readout")


def gen_split(seed, n):
    rng = np.random.default_rng(seed)
    total = 6 ** 6
    idx = rng.choice(total, size=n, replace=False)
    seq = np.zeros((n, 6), dtype=int)
    tmp = idx.copy()
    for k in range(5, -1, -1):
        seq[:, k] = tmp % 6
        tmp //= 6
    return seq


def make_data(data_seed):
    allseq = gen_split(data_seed, TRAIN + VAL + TEST)
    return {"train": allseq[:TRAIN], "val": allseq[TRAIN:TRAIN + VAL],
            "test": allseq[TRAIN + VAL:]}


def forward_seq(seq_idx, w, arm, steps=HORIZON):
    """Forward trajectory with tokens; seq_idx (B,6) ints.
    Returns pred (B,steps) readout, hs, ds, plus list of clamp coord indices per step."""
    b = seq_idx.shape[0]
    tokens = CODES[seq_idx]  # (B,6)
    h = np.zeros((b, w.shape[0]))
    if arm == "oneshot":
        h[:, :6] = tokens
    hs = [h.copy()]
    ds = []
    ps = []
    clamp_masks = []
    for j in range(steps):
        z = h @ w.T
        hraw, d = activation(z)
        if arm == "time_coord0" and j < INPUT_LEN:
            hraw[:, 0] = tokens[:, j]
            cmask = np.zeros(w.shape[0], dtype=bool)
            cmask[0] = True
        elif arm == "time_readout" and j < INPUT_LEN:
            hraw[:, 12] = tokens[:, j] / np.sqrt(2.0)
            hraw[:, 13] = -tokens[:, j] / np.sqrt(2.0)
            cmask = np.zeros(w.shape[0], dtype=bool)
            cmask[12] = cmask[13] = True
        else:
            cmask = None
        clamp_masks.append(cmask)
        h = hraw
        hs.append(h.copy())
        ds.append(d)
        ps.append((h[:, 12] - h[:, 13]) / np.sqrt(2.0))
    return np.stack(ps, axis=1), hs, ds, clamp_masks


def loss_grad_seq(seq_idx, y, w, arm, steps=HORIZON, times=OUT_TIMES, iv=None):
    times = np.asarray(times, dtype=int)
    y = np.asarray(y, dtype=float)
    if iv is None:
        iv = np.ones(len(times))
    pred, hs, ds, cmasks = forward_seq(seq_idx, w, arm, steps)
    e = pred[:, times] - y
    loss = float(np.mean(e ** 2 * iv[None, :]))
    direct = np.zeros_like(pred)
    direct[:, times] = 2.0 * e * iv[None, :] / (len(seq_idx) * len(times) * np.sqrt(2.0))
    g = np.zeros_like(w)
    adj = np.zeros((len(seq_idx), w.shape[0]))
    for j in range(steps - 1, -1, -1):
        adj[:, 12] += direct[:, j]
        adj[:, 13] -= direct[:, j]
        if cmasks[j] is not None:
            adj = adj.copy()
            adj[:, cmasks[j]] = 0.0
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def decode_codes(pred):
    # nearest code index for each scalar
    dist = np.abs(pred[..., None] - CODES[None, None, :])
    return np.argmin(dist, axis=-1)


def eval_metrics(seq_idx, w, arm):
    pred, _, _, _ = forward_seq(seq_idx, w, arm)
    out = pred[:, OUT_TIMES]  # (B,6) predicted reversed sequence
    target_seq = seq_idx[:, ::-1]
    target_codes = CODES[target_seq]
    mse = float(np.mean((out - target_codes) ** 2))
    dec = decode_codes(out)
    pos_acc = float(np.mean(dec == target_seq))
    exact = float(np.mean(np.all(dec == target_seq, axis=1)))
    return mse, pos_acc, exact


def init_w_orth(seed, width=WIDTH):
    rng = np.random.default_rng(seed + 1000)
    q, _ = np.linalg.qr(rng.normal(size=(width, width)))
    return q


def run_one(job):
    arm, seed, updates, ckpt_every = job
    data = make_data(880001)
    tr = data["train"]
    va = data["val"]
    te = data["test"]
    y_map = CODES[tr[:, ::-1]]  # reversed targets
    w = init_w_orth(seed, WIDTH)
    grad_diff = None
    if arm == "oneshot" and seed == 2101:
        b0 = tr[:32]
        y0 = y_map[:32]
        # compare our D0/oneshot BPTT against arc.core.loss_grad with explicit h0
        x0 = np.zeros((32, WIDTH)); x0[:, :6] = CODES[b0]
        l_ref, g_ref = loss_grad(x0, y0, w, HORIZON, OUT_TIMES, np.ones(6))
        l_my, g_my = loss_grad_seq(b0, y0, w, arm, HORIZON, OUT_TIMES, np.ones(6))
        grad_diff = float(np.max(np.abs(g_my - g_ref)))
    opt = AdamState.zeros(w)
    rng_b = np.random.default_rng(seed + 2000)
    batch_idx = [rng_b.integers(0, TRAIN, BATCH) for _ in range(updates)]
    iv = np.ones(6)
    curves = []
    gate_pos95 = None
    gate_exact95 = None
    t0 = time.perf_counter()
    for step in range(updates):
        idx = batch_idx[step]
        seq_b = tr[idx]
        y_b = y_map[idx]
        _, g = loss_grad_seq(seq_b, y_b, w, arm, HORIZON, OUT_TIMES, iv)
        w, opt = adam_update(w, opt, g, lr=LR, clip=CLIP)
        if (step + 1) % ckpt_every == 0 or step == 0:
            vmse, vpos, vexact = eval_metrics(va, w, arm)
            curves.append([step + 1, vmse, vpos, vexact])
            if gate_pos95 is None and vpos >= 0.95:
                gate_pos95 = step + 1
            if gate_exact95 is None and vexact >= 0.95:
                gate_exact95 = step + 1
    wall = time.perf_counter() - t0
    tmse, tpos, texact = eval_metrics(te, w, arm)
    vmse, vpos, vexact = eval_metrics(va, w, arm)
    row = {
        "arm": arm, "seed": seed, "width": WIDTH, "horizon": HORIZON,
        "updates": updates, "lr": LR, "checkpoint_every": ckpt_every,
        "val_mse_final": vmse, "val_pos_acc": vpos, "val_exact_acc": vexact,
        "test_mse": tmse, "test_pos_acc": tpos, "test_exact_acc": texact,
        "first_val_pos_acc_095": gate_pos95,
        "first_val_exact_acc_095": gate_exact95,
        "wall_seconds": wall,
        "grad_check_D0_max_diff": grad_diff,
    }
    return row, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="oneshot,time_coord0,time_readout")
    ap.add_argument("--seeds", default="2101,2102,2103,2104")
    ap.add_argument("--updates", type=int, default=UPDATES)
    ap.add_argument("--checkpoint-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="token_seq_v1")
    args = ap.parse_args()
    arms = args.arms.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    jobs = [(a, s, args.updates, args.checkpoint_every) for a in arms for s in seeds]
    rows, curves = [], []
    with Pool(args.workers) as pool:
        for row, curve in pool.imap_unordered(run_one, jobs):
            rows.append(row)
            curves.append({"arm": row["arm"], "seed": row["seed"], "curve": curve})
            print(f"{row['arm']} s{row['seed']}: test_exact={row['test_exact_acc']:.3f} "
                  f"pos={row['test_pos_acc']:.3f} mse={row['test_mse']:.4g} "
                  f"gate_exact95={row['first_val_exact_acc_095']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    rows.sort(key=lambda r: (r["arm"], r["seed"]))
    with open(HERE / f"io_time_{args.tag}_runs.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    summary = {}
    for a in arms:
        rs = [r for r in rows if r["arm"] == a]
        gpos = [r["first_val_pos_acc_095"] for r in rs if r["first_val_pos_acc_095"] is not None]
        gex = [r["first_val_exact_acc_095"] for r in rs if r["first_val_exact_acc_095"] is not None]
        summary[a] = {
            "n": len(rs),
            "median_test_mse": float(np.median([float(r["test_mse"]) for r in rs])),
            "median_test_pos_acc": float(np.median([float(r["test_pos_acc"]) for r in rs])),
            "median_test_exact_acc": float(np.median([float(r["test_exact_acc"]) for r in rs])),
            "median_val_mse_final": float(np.median([float(r["val_mse_final"]) for r in rs])),
            "gate_pos095_reached": len(gpos),
            "gate_pos095_median": float(np.median(gpos)) if gpos else None,
            "gate_exact095_reached": len(gex),
            "gate_exact095_median": float(np.median(gex)) if gex else None,
            "median_wall_seconds": float(np.median([float(r["wall_seconds"]) for r in rs])),
        }
    out = {
        "study": "io_time_token_seq_v1",
        "description": "Six-symbol reversal discrete token task; oneshot initial placement vs time-evolved input on coord0 or readout pair; Original ARC W/phi/readout fixed.",
        "task": "6 symbols, reversed 6 outputs at columns 6..11, unique seqs train4096/val512/test2048, width28 horizon12, orth init, Adam lr1e-3 2000 updates",
        "updates": args.updates, "arms": arms, "seeds": seeds,
        "summary": summary,
        "limits": "Derived input-IO pilot only; synthetic reversal, width28, 4 seeds, CPU NumPy; time-evolved input is not in frozen arc/core.py.",
    }
    (HERE / f"io_time_{args.tag}_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / f"io_time_{args.tag}_curves.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
