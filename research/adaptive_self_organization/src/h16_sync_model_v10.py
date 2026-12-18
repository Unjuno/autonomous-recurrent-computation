"""Sync mechanism v10: identical-shape linear-relaxation coupling control (H16/R18 v10)."""
from __future__ import annotations
import torch

from src.h16_sync_model import CoupledSyncARC, SyncOscillator


class SyncLinearCoupling(SyncOscillator):
    """Same tensors and 130 parameters as SyncOscillator, but linear phase relaxation and linear injection.

    Phase update: theta <- theta + dt*(omega + kappa*(obs - theta)).
    Injection:    h <- h + gate*((alpha*theta) @ P_inj^T).
    This isolates the oscillatory (sin/cos) dynamics from the rank-4 adaptive injection path.
    """

    def step(self, theta, h, phase_mode: str = "real", cut: bool = False):
        src = h[:, self.perm] if phase_mode == "broken" else h
        obs = torch.tanh(src @ self.P_obs.T)
        theta = theta + self.dt * (self.omega + self.kappa * (obs - theta))
        inj = self.gate * ((self.alpha * theta) @ self.P_inj.T)
        if cut:
            inj = inj.detach() * 0.0
        return theta, inj


class CoupledSyncARCV10(CoupledSyncARC):
    """Coupled ARC core whose sync module is either the oscillator or the linear-relaxation control."""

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
        coupling: str = "oscillator",
    ):
        super().__init__(width, horizon, seed, sync=sync, aux=aux, phase_mode=phase_mode, cut=cut, n_phase=n_phase, read_steps=read_steps)
        if sync and coupling == "linear":
            self.sync = SyncLinearCoupling(width, n_phase, seed)
