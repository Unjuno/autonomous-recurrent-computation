"""Sync mechanism v20: fixed random injection projection control (H16/R18 v20)."""
from __future__ import annotations

from src.h16_sync_model_v10 import CoupledSyncARCV10


class CoupledSyncARCV20(CoupledSyncARCV10):
    """Rank-configurable oscillator whose injection projection can be frozen at random init."""

    def freeze_p_inj(self) -> None:
        assert self.sync is not None
        self.sync.P_inj.requires_grad_(False)
