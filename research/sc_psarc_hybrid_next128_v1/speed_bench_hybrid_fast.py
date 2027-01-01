"""Evaluate inference speed of derived PS-ARC hybrid with a plain-phi eval path.

The stored checkpoint was trained with the exact custom-autograd `_PhiFn`
backend.  At inference no derivatives are needed, so this script implements
forward-only plain PyTorch phi (same formula, no custom autograd Function,
no derivative computation) and verifies output equivalence before timing.
Also records the as-implemented latency in the same process/protocol.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
from tinystories_data_next128 import codebook, get_data  # noqa: E402
from run_psarc_hybrid import HybridARC, token_bits, CTX, OUT_BITS, SQRT2  # noqa: E402

REPS = 50
WARMUP = 5
BATCHES = (1, 512)


def phi_h_plain(z):
    lo = z < -0.5
    hi = z > 0.5
    qlo = torch.clamp(1.0 + 0.8 * (-0.5 - z), min=1e-12)
    qhi = torch.clamp(1.0 + 4.0 * (z - 0.5), min=1e-12)
    hlo = -1.0 + 0.625 / qlo
    hhi = 1.0 - 0.375 / qhi
    hmid = z + 0.5 * z * z
    return torch.where(lo, hlo, torch.where(hi, hhi, hmid))


class HybridFastEval(HybridARC):
    def forward(self, x_ids):
        h = torch.zeros(len(x_ids), self.N, device=x_ids.device)
        if self.learn_embed:
            for t in range(CTX):
                h = phi_h_plain((h + self.E[x_ids[:, t].long()]) @ self.W_in.T)
        else:
            bits = token_bits(x_ids)
            for t in range(CTX):
                bx = bits[:, t, :] @ self.B.T
                h = phi_h_plain((h + bx) @ self.W_in.T)
        for t in range(self.prep):
            Wa = self.W_auto[t % self.K]
            h = phi_h_plain(h @ Wa.T)
        if self.learn_head:
            Wout = self.E if (self.tied and self.learn_embed) else self.H
            logits = (h @ Wout.T) / self.head_scale
            if not (self.tied and self.learn_embed):
                logits = logits + self.hbias
            return logits
        outs = []
        for t in range(OUT_BITS):
            Wa = self.W_auto[(self.prep + t) % self.K]
            h = phi_h_plain(h @ Wa.T)
            outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


def median_ms_gpu(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="speed_bench_hybrid_next128_fast.json")
    args = ap.parse_args()
    device = torch.device("cuda")
    blob = torch.load(args.checkpoint, map_location=device, weights_only=True)
    variant = blob["variant"]
    cfg = blob["cfg"]
    old = HybridARC(cfg, 0, device, init="orth", inject_scale=7.0).to(device)
    old.load_state_dict(blob["state_dict"])
    old.eval()
    fast = HybridFastEval(cfg, 0, device, init="orth", inject_scale=7.0).to(device)
    fast.load_state_dict(blob["state_dict"])
    fast.eval()
    data = get_data()
    codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
    xall = data["test_eval"]["x_ids"][:512].astype(np.int64)
    with torch.no_grad():
        o = old(torch.from_numpy(xall).to(device))
        f = fast(torch.from_numpy(xall).to(device))
    max_diff = float((o - f).abs().max().item())
    rows = []
    for batch in BATCHES:
        ids = torch.tensor(xall[:batch], dtype=torch.long, device=device)

        def e2e(net):
            with torch.no_grad():
                out = net(ids)
                if cfg["learn_head"]:
                    return out.argmax(dim=-1)
                d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
                return d2.argmin(dim=1)

        om, omn, omx = median_ms_gpu(lambda: e2e(old))
        fm, fmn, fmx = median_ms_gpu(lambda: e2e(fast))
        rows.append({
            "model": variant, "seed": int(blob["seed"]), "batch": batch,
            "width": cfg["width"], "cycle": cfg["cycle"], "prep": cfg["prep"],
            "as_implemented_ms_median": om,
            "plain_phi_eval_ms_median": fm,
            "plain_phi_eval_ms_min": fmn, "plain_phi_eval_ms_max": fmx,
            "plain_phi_eval_ms_per_window": fm / batch,
            "speedup_plain_vs_impl": om / fm,
            "max_abs_out_diff": max_diff,
            "decode_checksum": int(e2e(fast).sum().item() % 16),
            "decode_identical": bool(torch.equal(e2e(old), e2e(fast))),
        })
        print(variant, blob["seed"], "B", batch, "old", round(om, 3),
              "plain", round(fm, 3), "x", round(om / fm, 2), flush=True)
    out = {
        "study": "sc_psarc_hybrid_next128_speed_v1",
        "protocol": "CUDA RTX3080 Laptop GPU FP32, same protocol as arc_tinystories_next128_v1/speed_bench_next128.py; deterministic test windows; median 50 synchronized reps after 5 warmups; e2e encode+forward+decode; batch1 and batch512.",
        "checkpoint": str(Path(args.checkpoint).name),
        "raw_weights": True,
        "rows": rows,
        "limits": "Raw (non-EMA) saved weights; single seed/GPU; GPU latency includes Python/launch overhead; comparison to TF JSON uses same reported GPU model. Plain-phi path is exact inference-only re-expression, not a different architecture.",
    }
    (HERE / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
