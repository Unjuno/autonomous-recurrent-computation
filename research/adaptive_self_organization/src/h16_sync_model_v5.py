"""Sync mechanism v5: target-phase (clock) locking (H16/R18 v5)."""
from __future__ import annotations
import math
import torch

from src.h10_arc_jepa_v2_model import phi
from src.h16_sync_model import CoupledSyncARC  # frozen v1 base


class CoupledSyncARCV5(CoupledSyncARC):
    """Same coupled dynamics as v1 with a differentiable ideal-clock locking penalty."""

    def forward_time_lock(self, x, sync_active: bool = True, aux_active: bool = True):
        h = x
        theta = self.sync.init_state(x.shape[0]) if self.sync is not None else None
        outs = []
        lock = None
        n_lock = 0
        for step in range(1, self.horizon + 1):
            h = phi(h @ self.W.T)
            if self.sync is not None and sync_active:
                src = h[:, self.sync.perm] if self.phase_mode == "broken" else h
                obs = torch.tanh(src @ self.sync.P_obs.T)
                theta = theta + self.sync.dt * (self.sync.omega + self.sync.kappa * torch.sin(obs - theta))
                phi_s = math.pi * step / 6.0
                pen = (torch.sin(phi_s - theta) ** 2).mean()
                lock = pen if lock is None else lock + pen
                n_lock += 1
                inj = self.sync.gate * ((self.sync.alpha * torch.cos(theta)) @ self.sync.P_inj.T)
                h = h + inj
            if self.aux is not None and aux_active:
                h = h + self.aux(h)
            if step in self.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
        if lock is None:
            lock = torch.zeros(())
        else:
            lock = lock / n_lock
        return torch.stack(outs, dim=1), theta, lock
