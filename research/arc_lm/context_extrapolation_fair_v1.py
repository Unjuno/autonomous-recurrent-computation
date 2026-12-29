"""Matched-window context extrapolation check for the 10k input-bottleneck model.

Uses the same 512-token windows for:
  (a) continuous state across all 512 tokens (8x the training seq64 length),
  (b) state reset every 64 tokens (the training sequence length).
Positions 0..63 are identical between the two; positions 64..511 compare
continuation with vs without long context. No positional embeddings, fixed state.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import bpc
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_10k.pt")


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                              seed=0, e_in=32).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()
    res = {"study": "context_extrapolation_fair_v1",
           "trained_seq": 64, "eval_seq": 512, "batch": 16, "batches": 16,
           "params": model.params(), "mac_per_token": model.mac_per_token(),
           "state_floats": 266,
           "windows": {}}
    for split in ("val", "test"):
        ids = data[split]
        rng = torch.Generator().manual_seed(2026)
        n_batches, batch, seq, chunks = 16, 16, 512, 8
        starts = torch.randint(len(ids) - seq - 1, (n_batches, batch), generator=rng)
        cont_loss_sum, reset_loss_sum = 0.0, 0.0
        n_tail_tokens = 0
        first_block_diff = 0.0
        with torch.no_grad():
            for b in range(n_batches):
                x = torch.stack([ids[int(s):int(s) + seq] for s in starts[b]]).to(device)
                y = torch.stack([ids[int(s) + 1:int(s) + 1 + seq] for s in starts[b]]).to(device)
                logits_cont = model(x)
                logp_cont = F.log_softmax(logits_cont, dim=-1)
                # reset every 64 tokens
                logits_reset_parts = []
                for c in range(chunks):
                    logits_reset_parts.append(model(x[:, c * 64:(c + 1) * 64]))
                logits_reset = torch.cat(logits_reset_parts, dim=1)
                # first block identical
                first_block_diff = max(first_block_diff,
                                       float((logits_cont[:, :64] - logits_reset[:, :64]).abs().max()))
                # positions 64..511 (chunks 1..7)
                ytail = y[:, 64:].reshape(-1)
                lc = logits_cont[:, 64:].reshape(-1, 256)
                lr = logits_reset[:, 64:].reshape(-1, 256)
                cont_loss_sum += float(F.cross_entropy(lc, ytail, reduction="sum"))
                reset_loss_sum += float(F.cross_entropy(lr, ytail, reduction="sum"))
                n_tail_tokens += int(ytail.numel())
        cont_ce = cont_loss_sum / n_tail_tokens
        reset_ce = reset_loss_sum / n_tail_tokens
        res["windows"][split] = {
            "tail_positions": "64..511",
            "tail_tokens": n_tail_tokens,
            "continuous_val_bpc": bpc(cont_ce),
            "reset64_val_bpc": bpc(reset_ce),
            "delta_continuous_minus_reset64_bpc": bpc(cont_ce) - bpc(reset_ce),
            "first64_max_abs_logit_diff": first_block_diff,
        }
        print(split, res["windows"][split], flush=True)
    res["limits"] = ("Matched 512-token windows from held-out split; model trained only with seq=64. "
                     "Continuous vs reset-every-64 on same tokens isolates context beyond training length. "
                     "Single checkpoint/seed; derived architecture, NOT Original ARC.")
    (RESULTS / "context_extrapolation_fair_v1.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
