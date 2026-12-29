"""Long-stream (no reset) evaluation of K2 10k and K3 60k checkpoints.

Carries the recurrent state continuously over 16,384 test bytes with chunk=256
(no state reset between chunks) and compares against resetting every 64 tokens
on the same stream. Also reports chunk-wise bpc, state norms, and position-bin
bpc to check long-stream drift / stability. Derived only; NOT Original ARC.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
K2_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")
K3_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt")


def forward_stream(model, tokens, h):
    b, t = tokens.shape
    logits = []
    for step_t in range(t):
        tok_add = model.emb_scale * model.inp(model.emb(tokens[:, step_t]))
        h = h + tok_add
        fb_vec = torch.zeros(b, model.D, device=tokens.device)
        for i in range(model.inner):
            Wi = model.W[i % model.n_mats]
            z = h @ Wi.t() + model.feedback * fb_vec
            z = z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * model.gamma
            h = model.act(z)
            bits = (h[:, 12:14:2] - h[:, 13:15:2]) / math.sqrt(2.0)
            fb_vec = torch.zeros(b, model.D, device=tokens.device)
            fb_vec[:, :1] = bits
        logits.append(model.head(h))
    return torch.stack(logits, dim=1), h


def eval_continuous(model, ids, chunk, device):
    x_all = ids[:-1].to(device)
    y_all = ids[1:].to(device)
    h = torch.zeros(1, model.D, device=device)
    total_ce, total_n = 0.0, 0
    chunk_bpc, state_norms = [], []
    pos_ce = torch.zeros(chunk, device=device)
    pos_n = torch.zeros(chunk, device=device)
    with torch.no_grad():
        for start in range(0, len(x_all), chunk):
            x = x_all[start:start + chunk].unsqueeze(0)
            y = y_all[start:start + chunk].unsqueeze(0)
            logits, h = forward_stream(model, x, h)
            ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="none")
            total_ce += float(ce.sum())
            total_n += int(ce.numel())
            chunk_bpc.append(float(ce.mean() / math.log(2.0)))
            state_norms.append(float(h.norm()))
            # per-position CE
            ce2 = F.cross_entropy(logits.reshape(chunk, 256), y.reshape(chunk), reduction="none")
            pos_ce += ce2
            pos_n += 1
    return {"bpc": total_ce / total_n / math.log(2.0),
            "chunk_bpc": chunk_bpc, "state_norms": state_norms,
            "pos_bpc": (pos_ce / pos_n).detach().cpu().tolist(),
            "final_state_norm": float(h.norm()), "max_abs_state": float(h.abs().max())}


def eval_reset64(model, ids, device):
    x_all = ids[:-1].to(device)
    y_all = ids[1:].to(device)
    total_ce, total_n = 0.0, 0
    pos_ce = torch.zeros(64, device=device)
    pos_n = torch.zeros(64, device=device)
    with torch.no_grad():
        for start in range(0, len(x_all), 64):
            x = x_all[start:start + 64].unsqueeze(0)
            y = y_all[start:start + 64].unsqueeze(0)
            h0 = torch.zeros(1, model.D, device=device)
            logits, _ = forward_stream(model, x, h0)
            ce2 = F.cross_entropy(logits.reshape(64, 256), y.reshape(64), reduction="none")
            total_ce += float(ce2.sum())
            total_n += int(ce2.numel())
            pos_ce += ce2
            pos_n += 1
    return {"bpc": total_ce / total_n / math.log(2.0),
            "pos_bpc": (pos_ce / pos_n).detach().cpu().tolist()}


def load_model(kind, device):
    if kind == "K2_M2_D315_10k":
        ck = torch.load(K2_CKPT, map_location=device)
        m = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(ck["state_dict"])
    else:
        m = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                              seed=0, e_in=32).to(device)
        m.load_state_dict(torch.load(K3_CKPT, map_location=device))
    m.eval()
    return m


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    N = 16384
    ids = data["test"][:N + 1].clone()
    res = {"study": "streaming_eval_v1", "tokens": N, "chunk": 256,
           "reset_window": 64, "split": "test[:N+1]", "models": {}}
    for kind in ("K2_M2_D315_10k", "K3_M3_D266_60k"):
        m = load_model(kind, device)
        # sanity: forward_stream matches model forward on a short chunk
        torch.manual_seed(0)
        xchk = torch.randint(0, 256, (2, 16), device=device)
        with torch.no_grad():
            ref = m(xchk)
            got, _ = forward_stream(m, xchk, torch.zeros(2, m.D, device=device))
        chk_diff = float((ref - got).abs().max())
        cont = eval_continuous(m, ids, 256, device)
        rst = eval_reset64(m, ids, device)
        res["models"][kind] = {
            "params": m.params(), "mac_per_token": m.mac_per_token(),
            "state_floats": m.D, "forward_stream_check_diff": chk_diff,
            "continuous": cont, "reset64": rst,
            "delta_continuous_minus_reset64": cont["bpc"] - rst["bpc"],
            "summary": {"continuous_bpc": cont["bpc"], "reset64_bpc": rst["bpc"]},
        }
        print(kind, "check", chk_diff, "continuous", round(cont["bpc"], 4),
              "reset64", round(rst["bpc"], 4),
              "delta", round(cont["bpc"] - rst["bpc"], 4), flush=True)
    res["limits"] = ("16,384-token test stream (single seed), state carried without reset across 256-token chunks; "
                     "reset64 resets every 64; checkpoints K2 10k and K3 60k; derived, NOT Original ARC.")
    (RESULTS / "streaming_eval_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
