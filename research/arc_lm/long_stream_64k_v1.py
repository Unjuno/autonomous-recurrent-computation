"""64k-token no-reset stream evaluation + cross-episode state-carry test."""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from streaming_eval_v1 import forward_stream, eval_continuous, eval_reset64, load_model
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def cross_episode_eval(model, ids, device, n_episodes=64, ep_len=128):
    # select well-separated episodes from test split
    step = (len(ids) - ep_len - 1) // n_episodes
    eps = [ids[i * step:i * step + ep_len + 1] for i in range(n_episodes)]
    res = {}
    for mode in ("carry_across_episodes", "reset_per_episode"):
        h = torch.zeros(1, model.D, device=device)
        tot, n = 0.0, 0
        first_tok_ce, first_tok_n = 0.0, 0
        with torch.no_grad():
            for ep in eps:
                if mode == "reset_per_episode":
                    h = torch.zeros(1, model.D, device=device)
                x = ep[:-1].unsqueeze(0).to(device)
                y = ep[1:].unsqueeze(0).to(device)
                logits, h = forward_stream(model, x, h)
                ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum")
                tot += float(ce)
                n += int(y.numel())
                # loss on first token of each episode (positions 0..15 aggregate)
                ce_first = F.cross_entropy(logits[:, :16].reshape(-1, 256), y[:, :16].reshape(-1), reduction="sum")
                first_tok_ce += float(ce_first); first_tok_n += int(y[:, :16].numel())
        res[mode] = {"bpc": tot / n / math.log(2.0),
                     "first16_bpc": first_tok_ce / first_tok_n / math.log(2.0)}
    res["delta_carry_minus_reset"] = res["carry_across_episodes"]["bpc"] - res["reset_per_episode"]["bpc"]
    return res


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    out = {"study": "long_stream_64k_v1", "stream_tokens": 65536,
           "chunk": 256, "models": {}}
    N = 65536
    ids = data["test"][:N + 1].clone()
    for kind in ("K2_M2_D315_10k", "K3_M3_D266_60k"):
        m = load_model(kind, device)
        cont = eval_continuous(m, ids, 256, device)
        rst = eval_reset64(m, ids, device)
        ce = cross_episode_eval(m, data["test"], device)
        out["models"][kind] = {
            "continuous_bpc": cont["bpc"], "reset64_bpc": rst["bpc"],
            "delta_continuous_minus_reset64": cont["bpc"] - rst["bpc"],
            "state_norms_first_last_max": [cont["state_norms"][0], cont["state_norms"][-1], max(cont["state_norms"])],
            "chunk_bpc_first_last": [cont["chunk_bpc"][0], cont["chunk_bpc"][-1]],
            "cross_episode": ce,
        }
        print(kind, "64k cont", round(cont["bpc"], 4), "reset64", round(rst["bpc"], 4),
              "delta", round(cont["bpc"] - rst["bpc"], 4),
              "cross-episode delta", round(ce["delta_carry_minus_reset"], 4), flush=True)
    out["limits"] = ("65,536-token test stream, 256-token chunks, no reset; cross-episode = 64 well-separated "
                     "128-token episodes from test: carry state across unrelated episodes vs reset each episode. "
                     "Derived checkpoints, NOT Original ARC.")
    (RESULTS / "long_stream_64k_v1.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
