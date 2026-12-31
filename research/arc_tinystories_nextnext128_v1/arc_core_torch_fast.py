"""Exact PyTorch implementation of frozen Original ARC dynamics for training.

Architecture identical to arc/core.py: one dense shared W, fixed bounded
piecewise-quadratic activation, fixed differential readout (12,13), one-shot
input. Only the computational backend differs (GPU/autograd); no extra
parameters or learned modules. Verified against arc.core in
verify_core_equivalence.py.
"""
from __future__ import annotations
import math
import torch

SQRT2 = math.sqrt(2.0)


def phi_torch(z):
    lo = z < -0.5
    hi = z > 0.5
    qlo = torch.clamp(1.0 + 0.8 * (-0.5 - z), min=1e-12)
    qhi = torch.clamp(1.0 + 4.0 * (z - 0.5), min=1e-12)
    hlo = -1.0 + 0.625 / qlo
    dlo = 0.5 / (qlo * qlo)
    hhi = 1.0 - 0.375 / qhi
    dhi = 1.5 / (qhi * qhi)
    hmid = z + 0.5 * z * z
    dmid = 1.0 + z
    h = torch.where(lo, hlo, torch.where(hi, hhi, hmid))
    d = torch.where(lo, dlo, torch.where(hi, dhi, dmid))
    return h, d


class _PhiFn(torch.autograd.Function):
    """Exact phi forward storing only its derivative d for cheap backward."""
    @staticmethod
    def forward(ctx, z):
        lo = z < -0.5
        hi = z > 0.5
        qlo = torch.clamp(1.0 + 0.8 * (-0.5 - z), min=1e-12)
        qhi = torch.clamp(1.0 + 4.0 * (z - 0.5), min=1e-12)
        hlo = -1.0 + 0.625 / qlo
        dlo = 0.5 / (qlo * qlo)
        hhi = 1.0 - 0.375 / qhi
        dhi = 1.5 / (qhi * qhi)
        hmid = z + 0.5 * z * z
        dmid = 1.0 + z
        h = torch.where(lo, hlo, torch.where(hi, hhi, hmid))
        d = torch.where(lo, dlo, torch.where(hi, dhi, dmid))
        ctx.save_for_backward(d)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        d, = ctx.saved_tensors
        return grad_h * d


def rollout_torch(x, w, steps, keep=False):
    h = x
    outs = []
    hs, ds = ([x], []) if keep else (None, None)
    for _ in range(steps):
        z = h @ w.T
        if keep:
            h, d = phi_torch(z)
            hs.append(h)
            ds.append(d)
        else:
            h = _PhiFn.apply(z)
        outs.append((h[:, 12] - h[:, 13]) / SQRT2)
    out = torch.stack(outs, dim=1)
    return (out, hs, ds) if keep else out


def nll_loss_torch(x, w, y_idx, times, codes, sigma2=0.5, n_steps=None):
    if n_steps is None:
        n_steps = int(times.max().item()) + 1
    out = rollout_torch(x, w, n_steps)[:, times]
    d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
    logits = -d2 / (2.0 * sigma2)
    logp = torch.log_softmax(logits, dim=1)
    return -logp[torch.arange(x.shape[0], device=x.device), y_idx].mean()


def mse_loss_torch(x, w, y, steps, times, invvar):
    out = rollout_torch(x, w, steps)[:, times]
    return (((out - y) ** 2) * invvar[None, :]).mean()
