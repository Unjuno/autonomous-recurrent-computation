"""Cheap simulation on a trained checkpoint: spectral truncation and RMSNorm-at-inference.

Tests whether the learned dense transition W is effectively low-rank (supports
low-rank parameterization) and how much RMSNorm could help at inference.
No training. Uses the frozen w1024 40k cosine checkpoint.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from arc_step_lm_v1 import ARCStepLM
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_cosine_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


class ARCStepLMRMS(ARCStepLM):
    """Inference-only variant: RMSNorm on preactivation z before gelu."""

    def forward(self, tokens):
        b, t = tokens.shape
        h = torch.zeros(b, self.width, device=tokens.device)
        logits = []
        for step_tok in range(t):
            h = h + self.emb(tokens[:, step_tok])
            bit = torch.zeros(b, device=tokens.device)
            for _ in range(self.inner):
                z = h @ self.W.T + self.feedback * bit[:, None] * self.u[None, :]
                z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
                h = F.gelu(z)
                bit = (h[:, 12] - h[:, 13]) / math.sqrt(2.0)
            logits.append(self.head(h))
        return torch.stack(logits, dim=1)


def rms_eval(model, data, dev, batch=16, seq=64, batches=16):
    model.eval()
    out = {}
    for split in ("val", "test"):
        with torch.no_grad():
            out[split] = bpc(evaluate(model, data[split], batch, seq, dev, batches=batches))
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    ckpt = torch.load(HERE / "checkpoints" / "stepLM_bytes_cos_20m_w1024_in2_40k_lr0005_s0.pt",
                      map_location="cpu")
    W = ckpt["W"].float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    width = W.shape[0]
    rec = {"study": "ckpt_spectral_truncation_v1", "checkpoint": "stepLM_bytes_cos_20m_w1024_in2_40k_lr0005_s0.pt",
           "width": width, "inner": 2, "sv_max": float(S[0]), "sv_min": float(S[-1]),
           "stable_rank": float((S.pow(2).sum() / S[0].pow(2))), "eval_batches": 16}
    base = ARCStepLM(256, width=width, inner_steps=2, seed=0).to(dev)
    base.load_state_dict(ckpt)
    with torch.no_grad():
        base.W.copy_(W.to(dev))
    rec["baseline"] = rms_eval(base, data, dev)

    # RMSNorm at inference (no retraining).
    rms = ARCStepLMRMS(256, width=width, inner_steps=2, seed=0).to(dev)
    rms.load_state_dict(ckpt)
    rec["inference_rms"] = rms_eval(rms, data, dev)

    # Spectral truncation of W to rank k (SVD on CPU, truncated W copied to GPU).
    trunc = []
    for k in [512, 384, 256, 192, 128, 96, 64, 48, 32, 16]:
        Wk = (U[:, :k] * S[:k]) @ Vh[:k, :]
        with torch.no_grad():
            base.W.copy_(Wk.to(dev))
        r = rms_eval(base, data, dev)
        trunc.append({"rank": k, "val_bpc": r["val"], "test_bpc": r["test"],
                      "delta_val_vs_baseline": r["val"] - rec["baseline"]["val"]})
        print(f"rank {k}: val={r['val']:.4f} test={r['test']:.4f} "
              f"(delta {r['val'] - rec['baseline']['val']:+.4f})", flush=True)
    rec["truncation"] = trunc

    # Spectral normalization of W to max singular value 1.
    with torch.no_grad():
        base.W.copy_((W / S[0]).to(dev))
    rec["spectral_norm_1"] = rms_eval(base, data, dev)

    (RESULTS / "ckpt_spectral_truncation_v1.json").write_text(json.dumps(rec, indent=2) + "\n",
                                                             encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
