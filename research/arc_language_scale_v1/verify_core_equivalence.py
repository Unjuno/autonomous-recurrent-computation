"""Verify PyTorch ARC training backend against frozen arc.core.

Checks forward output, MSE loss+gradient, and NLL loss+gradient (against an
explicit FP64 NumPy BPTT reference) on random data in float64. Saves
core_equivalence.json.
"""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from arc.core import activation, loss_grad, rollout, READ  # noqa: E402
from arc_core_torch import phi_torch, rollout_torch, nll_loss_torch, mse_loss_torch  # noqa: E402

SQRT2 = math.sqrt(2.0)


def numpy_nll_grad(x, w, y_idx, times, codes, sigma2=0.5):
    steps = int(times.max()) + 1
    pred, hs, ds = rollout(x, w, steps, keep=True)
    o = pred[:, times]
    d2 = ((o[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * sigma2)
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    p = ex / ex.sum(axis=1, keepdims=True)
    loss = float(-np.mean(np.log(np.maximum(p[np.arange(len(y_idx)), y_idx], 1e-300))))
    delta_o = (p @ codes - codes[y_idx]) / (sigma2 * len(y_idx))
    direct = np.zeros_like(pred)
    direct[:, times] = delta_o / SQRT2
    g = np.zeros_like(w)
    adj = np.zeros_like(x)
    for j in range(steps - 1, -1, -1):
        adj[:, 12] += direct[:, j]
        adj[:, 13] -= direct[:, j]
        dz = adj * ds[j]
        g += dz.T @ hs[j]
        adj = dz @ w
    return loss, g


def main():
    rng = np.random.default_rng(123)
    B, N, steps = 8, 16, 8
    x = rng.normal(size=(B, N)) * 0.2
    x[:, :16] = rng.choice([-1.0, 1.0], size=(B, 16))
    w = rng.normal(size=(N, N)) / math.sqrt(N)
    times = np.array([4, 5, 6, 7])
    codes = np.array([[-1.0 if ((k >> b) & 1) == 0 else 1.0 for b in range(4)]
                      for k in range(16)], dtype=np.float64)
    y_idx = rng.integers(0, 16, size=B)
    xt = torch.tensor(x, dtype=torch.float64)
    wt = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    codes_t = torch.tensor(codes, dtype=torch.float64)
    times_t = torch.tensor(times, dtype=torch.long)
    y_t = torch.tensor(y_idx, dtype=torch.long)
    checks = {}

    out_np = rollout(x, w, steps)
    out_pt = rollout_torch(xt, wt, steps).detach().numpy()
    checks["forward_max_abs_diff"] = float(np.max(np.abs(out_np - out_pt)))

    # activation/derivative check
    z = rng.normal(size=(4, N)) * 1.5
    h_np, d_np = activation(z)
    ht, dt = phi_torch(torch.tensor(z, dtype=torch.float64))
    checks["activation_max_abs_diff"] = float(max(
        np.max(np.abs(h_np - ht.numpy())), np.max(np.abs(d_np - dt.numpy()))))

    # MSE loss/gradient
    y = rng.normal(size=(B, len(times))) * 0.2
    iv = rng.uniform(0.5, 2.0, size=len(times))
    loss_np, g_np = loss_grad(x, y, w, steps, times, iv)
    loss_pt = mse_loss_torch(xt, wt, torch.tensor(y), steps, times_t, torch.tensor(iv))
    loss_pt.backward()
    checks["mse_loss_abs_diff"] = float(abs(loss_np - float(loss_pt.item())))
    checks["mse_grad_max_abs_diff"] = float(np.max(np.abs(g_np - wt.grad.numpy())))

    # NLL loss/gradient
    wt.grad = None
    loss_nll_np, g_nll_np = numpy_nll_grad(x, w, y_idx, times, codes)
    loss_nll_pt = nll_loss_torch(xt, wt, y_t, times_t, codes_t)
    loss_nll_pt.backward()
    checks["nll_loss_abs_diff"] = float(abs(loss_nll_np - float(loss_nll_pt.item())))
    checks["nll_grad_max_abs_diff"] = float(np.max(np.abs(g_nll_np - wt.grad.numpy())))

    checks["pass"] = bool(
        checks["forward_max_abs_diff"] <= 1e-12 and
        checks["activation_max_abs_diff"] <= 1e-12 and
        checks["mse_loss_abs_diff"] <= 1e-12 and
        checks["mse_grad_max_abs_diff"] <= 1e-10 and
        checks["nll_loss_abs_diff"] <= 1e-12 and
        checks["nll_grad_max_abs_diff"] <= 1e-10)
    checks["tolerances"] = {"forward": 1e-12, "activation": 1e-12, "mse_loss": 1e-12,
                            "mse_grad": 1e-10, "nll_loss": 1e-12, "nll_grad": 1e-10}
    checks["config"] = {"B": B, "N": N, "steps": steps, "times": times.tolist(), "dtype": "float64"}
    (HERE / "core_equivalence.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))
    assert checks["pass"]


if __name__ == "__main__":
    main()
