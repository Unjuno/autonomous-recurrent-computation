"""Verify arc_core_torch_fast equals verified arc_core_torch (forward + gradients)."""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "arc_language_scale_v1"))
import arc_core_torch as orig
import arc_core_torch_fast as fast


def main():
    torch.manual_seed(0)
    B, N, steps = 16, 64, 19
    x = torch.randn(B, N, device="cuda", dtype=torch.float64)
    w0 = torch.randn(N, N, device="cuda", dtype=torch.float64) / math.sqrt(N)
    codes = torch.randn(16, 15, device="cuda", dtype=torch.float64)
    y = torch.randint(0, 16, (B,), device="cuda")
    times = torch.arange(4, 19, device="cuda")
    out1 = orig.rollout_torch(x, w0, steps)
    out2 = fast.rollout_torch(x, w0, steps)
    fwd = float((out1 - out2).abs().max())
    w1 = w0.clone().requires_grad_(True)
    w2 = w0.clone().requires_grad_(True)
    l1 = orig.nll_loss_torch(x, w1, y, times, codes, sigma2=0.9375, n_steps=steps)
    l2 = fast.nll_loss_torch(x, w2, y, times, codes, sigma2=0.9375, n_steps=steps)
    ldiff = float((l1 - l2).abs())
    l1.backward(); l2.backward()
    gdiff = float((w1.grad - w2.grad).abs().max())
    out = {"forward_max_abs_diff": fwd, "nll_loss_abs_diff": ldiff,
           "nll_grad_max_abs_diff": gdiff,
           "pass": fwd <= 1e-12 and ldiff <= 1e-12 and gdiff <= 1e-10,
           "config": {"B": B, "N": N, "steps": steps, "dtype": "float64"}}
    (HERE / "fast_backend_equivalence.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    assert out["pass"]


if __name__ == "__main__":
    main()
