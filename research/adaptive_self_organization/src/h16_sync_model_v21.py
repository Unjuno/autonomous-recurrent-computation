"""Sync mechanism v21: readout-vs-state injection location at matched capacity (H16/R18 v21)."""
from __future__ import annotations
import math
import torch

from src.h10_arc_jepa_v2_model import phi
from src.h16_sync_model_v20 import CoupledSyncARCV20


class CoupledSyncARCV21(CoupledSyncARCV20):
    """Injection either into the full state or only into the readout pair h[12],h[13]."""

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
        injection_location: str = "state",
    ):
        super().__init__(
            width, horizon, seed, sync=sync, aux=aux, phase_mode=phase_mode, cut=cut,
            n_phase=n_phase, read_steps=read_steps, coupling=coupling,
        )
        assert injection_location in ("state", "readout")
        self.injection_location = injection_location

    def forward(self, x, sync_active: bool = True, aux_active: bool = True):
        h = x
        theta = self.sync.init_state(x.shape[0]) if self.sync is not None else None
        mask = torch.zeros(self.width, dtype=x.dtype, device=x.device)
        mask[12] = 1.0
        mask[13] = 1.0
        outs = []
        for step in range(1, self.horizon + 1):
            h = phi(h @ self.W.T)
            if self.sync is not None and sync_active:
                theta, inj = self.sync.step(theta, h, self.phase_mode, self.cut)
                if self.injection_location == "readout":
                    h = h + inj * mask
                else:
                    h = h + inj
            if self.aux is not None and aux_active:
                h = h + self.aux(h)
            if step in self.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        return torch.stack(outs, dim=1), theta
