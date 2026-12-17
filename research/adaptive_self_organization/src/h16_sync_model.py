"""Independent synchronization mechanism coupled to an ARC-style recurrent core (H16/R18 v1)."""
from __future__ import annotations
import math
import numpy as np
import torch
import torch.nn as nn

from src.h10_arc_jepa_v2_model import phi  # frozen piecewise-rational nonlinearity, file unchanged

READ_A, READ_B = 12, 13
N_HIDDEN = 12


class SyncOscillator(nn.Module):
    """Independent phase state with its own parameters, coupled to the ARC recurrence.

    Parameters (130): omega4, kappa4, alpha4, theta0 4, dt1, gate1, P_obs 4x14, P_inj 14x4.
    """

    def __init__(self, width: int = 14, n_phase: int = 4, seed: int = 0):
        super().__init__()
        self.width, self.n_phase = int(width), int(n_phase)
        self.omega = nn.Parameter(torch.linspace(0.2, 1.0, n_phase))
        self.kappa = nn.Parameter(torch.full((n_phase,), 0.5))
        self.alpha = nn.Parameter(torch.ones(n_phase))
        self.theta0 = nn.Parameter(torch.zeros(n_phase))
        self.dt = nn.Parameter(torch.tensor(0.5))
        self.gate = nn.Parameter(torch.tensor(0.1))
        self.P_obs = nn.Parameter(torch.randn(n_phase, width) * 0.1)
        self.P_inj = nn.Parameter(torch.randn(width, n_phase) * 0.1)
        perm = np.random.default_rng(int(seed)).permutation(width)
        self.register_buffer("perm", torch.tensor(perm, dtype=torch.long))

    def init_state(self, batch: int) -> torch.Tensor:
        return self.theta0.unsqueeze(0).expand(batch, -1)

    def step(self, theta, h, phase_mode: str = "real", cut: bool = False):
        src = h[:, self.perm] if phase_mode == "broken" else h
        obs = torch.tanh(src @ self.P_obs.T)
        theta = theta + self.dt * (self.omega + self.kappa * torch.sin(obs - theta))
        inj = self.gate * ((self.alpha * torch.cos(theta)) @ self.P_inj.T)
        if cut:
            inj = inj.detach() * 0.0
        return theta, inj


class AuxSameCapacity(nn.Module):
    """Non-synchronous feedforward auxiliary with exactly 130 parameters (same as sync)."""

    def __init__(self, width: int = 14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 4), nn.Tanh(), nn.Linear(4, width))

    def forward(self, h):
        return self.net(h)


class CoupledSyncARC(nn.Module):
    """ARC-style fixed-state dense recurrence with optional coupled sync/aux injection."""

    def __init__(
        self,
        width: int = 14,
        horizon: int = 6,
        seed: int = 0,
        sync: bool = False,
        aux: bool = False,
        phase_mode: str = "real",
        cut: bool = False,
        n_phase: int = 4,
        read_steps=(2, 4, 6),
    ):
        super().__init__()
        self.width, self.horizon = int(width), int(horizon)
        self.phase_mode, self.cut = phase_mode, bool(cut)
        self.read_steps = tuple(int(v) for v in read_steps)
        rng = np.random.default_rng(int(seed))
        q, r = np.linalg.qr(rng.normal(size=(width, width)))
        w0 = q * np.where(np.diag(r) >= 0, 1.0, -1.0)
        self.W = nn.Parameter(torch.tensor(w0, dtype=torch.float32))
        self.sync = SyncOscillator(width, n_phase, seed) if sync else None
        self.aux = AuxSameCapacity(width) if aux else None

    def forward(self, x, sync_active: bool = True, aux_active: bool = True):
        h = x
        theta = self.sync.init_state(x.shape[0]) if self.sync is not None else None
        outs = []
        for step in range(1, self.horizon + 1):
            h = phi(h @ self.W.T)
            if self.sync is not None and sync_active:
                theta, inj = self.sync.step(theta, h, self.phase_mode, self.cut)
                h = h + inj
            if self.aux is not None and aux_active:
                h = h + self.aux(h)
            if step in self.read_steps:
                outs.append((h[:, READ_A] - h[:, READ_B]) / math.sqrt(2.0))
        return torch.stack(outs, dim=1), theta
