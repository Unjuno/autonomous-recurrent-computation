"""Sync mechanism v24: scalar-readout injection option on top of v21 (H16/R18 v24)."""
from __future__ import annotations
import math
import torch

from src.h10_arc_jepa_v2_model import phi
from src.h16_sync_model_v21 import CoupledSyncARCV21


class CoupledSyncARCV24(CoupledSyncARCV21):
    """v21 coupled core allowing injection_location='scalar' (readout scalar only)."""

    def __init__(self, *args, **kwargs):
        loc = kwargs.get("injection_location", "state")
        if loc == "scalar":
            # the frozen v21 parent only accepts state/readout; construct as state then override
            kwargs["injection_location"] = "state"
            super().__init__(*args, **kwargs)
            self.injection_location = "scalar"
        else:
            super().__init__(*args, **kwargs)

    def forward(self, x, sync_active: bool = True, aux_active: bool = True):
        if self.injection_location != "scalar":
            return super().forward(x, sync_active=sync_active, aux_active=aux_active)
        h = x
        theta = self.sync.init_state(x.shape[0]) if self.sync is not None else None
        outs = []
        for step in range(1, self.horizon + 1):
            h = phi(h @ self.W.T)
            inj_scalar = None
            if self.sync is not None and sync_active:
                theta, inj = self.sync.step(theta, h, self.phase_mode, self.cut)
                inj_scalar = (inj[:, 12] - inj[:, 13]) / math.sqrt(2.0)
            if self.aux is not None and aux_active:
                h = h + self.aux(h)
            if step in self.read_steps:
                out_t = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
                if inj_scalar is not None:
                    out_t = out_t + inj_scalar
                outs.append(out_t)
        return torch.stack(outs, dim=1), theta
