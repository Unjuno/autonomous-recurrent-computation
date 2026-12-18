"""Sync mechanism v18: injection-shape controls (frozen-phase oscillator, fixed random phase) (H16/R18 v18)."""
from __future__ import annotations
import math
import numpy as np
import torch

from src.h16_sync_model import CoupledSyncARC, SyncOscillator


class RandomPhaseOscillator(SyncOscillator):
    """Rank-4 time-varying injection with a fixed random phase sequence.

    Only alpha, gate and P_inj are learnable (61 active parameters); the phase
    sequence is frozen, so this is a shape-matched non-synchronous control.
    """

    def __init__(self, width: int = 14, n_phase: int = 4, seed: int = 0, horizon: int = 6):
        super().__init__(width, n_phase, seed)
        rng = np.random.default_rng(int(seed) + 500000)
        seq = rng.uniform(-math.pi, math.pi, (int(horizon), int(n_phase)))
        self.register_buffer("phase_seq", torch.tensor(seq, dtype=torch.float32))
        self._t = 0

    def init_state(self, batch: int) -> torch.Tensor:
        self._t = 0
        return torch.zeros(batch, self.n_phase)

    def step(self, theta, h, phase_mode: str = "real", cut: bool = False):
        th = self.phase_seq[min(self._t, self.phase_seq.shape[0] - 1)].unsqueeze(0).expand(h.shape[0], -1)
        self._t += 1
        inj = self.gate * ((self.alpha * torch.cos(th)) @ self.P_inj.T)
        if cut:
            inj = inj.detach() * 0.0
        return th, inj


class CoupledSyncARCV18(CoupledSyncARC):
    """Coupled ARC core with oscillator, frozen-phase oscillator or fixed-random phase injection."""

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
        variant: str = "oscillator",
    ):
        super().__init__(width, horizon, seed, sync=sync, aux=aux, phase_mode=phase_mode, cut=cut, n_phase=n_phase, read_steps=read_steps)
        if not sync:
            return
        if variant == "random":
            self.sync = RandomPhaseOscillator(width, n_phase, seed, horizon)
            for name in ("omega", "kappa", "theta0", "dt", "P_obs"):
                getattr(self.sync, name).requires_grad_(False)
        elif variant == "frozen":
            for name in ("omega", "kappa", "theta0", "dt", "P_obs"):
                getattr(self.sync, name).requires_grad_(False)
