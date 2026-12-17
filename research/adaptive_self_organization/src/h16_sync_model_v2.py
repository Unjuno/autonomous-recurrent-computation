"""Sync mechanism v2: wider phase bank, configurable aux and phase diagnostics (H16/R18 v2)."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

from src.h10_arc_jepa_v2_model import phi
from src.h16_sync_model import CoupledSyncARC, SyncOscillator, AuxSameCapacity, N_HIDDEN  # frozen v1 pieces


class AuxMLP(nn.Module):
    """Non-synchronous feedforward auxiliary with configurable width."""

    def __init__(self, width: int = 14, hidden: int = 9):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.Tanh(), nn.Linear(hidden, width))

    def forward(self, h):
        return self.net(h)


class CoupledSyncARCV2(CoupledSyncARC):
    """Same coupled dynamics as v1 with configurable aux width and phase diagnostics."""

    def __init__(
        self,
        width: int = 14,
        horizon: int = 6,
        seed: int = 0,
        sync: bool = False,
        aux: bool = False,
        aux_hidden: int = 9,
        phase_mode: str = "real",
        cut: bool = False,
        n_phase: int = 4,
        read_steps=(2, 4, 6),
    ):
        super().__init__(width, horizon, seed, sync=sync, aux=False, phase_mode=phase_mode, cut=cut, n_phase=n_phase, read_steps=read_steps)
        self.aux = AuxMLP(width, aux_hidden) if aux else None

    def forward_diag(self, x, sync_active: bool = True, aux_active: bool = True):
        h = x
        theta = self.sync.init_state(x.shape[0]) if self.sync is not None else None
        outs = []
        lock_err = []
        order = []
        with torch.no_grad():
            for step in range(1, self.horizon + 1):
                h = phi(h @ self.W.T)
                if self.sync is not None and sync_active:
                    src = h[:, self.sync.perm] if self.phase_mode == "broken" else h
                    obs = torch.tanh(src @ self.sync.P_obs.T)
                    lock_err.append(float(torch.abs(torch.sin(obs - theta)).mean().item()))
                    cos_m = torch.cos(theta).mean(dim=1)
                    sin_m = torch.sin(theta).mean(dim=1)
                    order.append(float(torch.sqrt(cos_m * cos_m + sin_m * sin_m).mean().item()))
                    theta, inj = self.sync.step(theta, h, self.phase_mode, self.cut)
                    h = h + inj
                if self.aux is not None and aux_active:
                    h = h + self.aux(h)
                if step in self.read_steps:
                    outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        res = torch.stack(outs, dim=1)
        phase_order = float(np.mean(order)) if order else None
        phase_lock_error = float(np.mean(lock_err)) if lock_err else None
        return res, phase_order, phase_lock_error
