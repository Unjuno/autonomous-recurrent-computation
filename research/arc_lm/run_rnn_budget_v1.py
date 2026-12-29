"""Budget-compliant GRU/LSTM byte step-LM baselines (derived).

rank-32 input embedding -> cuDNN GRU/LSTM (D=240/256 or 216/224) -> untied head.
Batch16 seq64, cosine lr3e-3->3e-4, EMA0.99, 2000 steps, CUDA-graph trainer.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn as nn

from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("gru_D256_e32", dict(kind="gru", D=256, e_in=32, layers=1)),
    ("gru_D240_e32", dict(kind="gru", D=240, e_in=32, layers=1)),
    ("lstm_D216_e32", dict(kind="lstm", D=216, e_in=32, layers=1)),
    ("lstm_D224_e32", dict(kind="lstm", D=224, e_in=32, layers=1)),
    ("gru2_D160_e32", dict(kind="gru", D=160, e_in=32, layers=2)),
    ("lstm2_D136_e32", dict(kind="lstm", D=136, e_in=32, layers=2)),
    ("gru3_D120_e32", dict(kind="gru", D=120, e_in=32, layers=3)),
    ("lstm3_D104_e32", dict(kind="lstm", D=104, e_in=32, layers=3)),
]
DEFAULTS = dict(steps=2000, seq=64, batch=16, lr=0.003, lr_min=0.0003, seed=0,
                ema_decay=0.99, weight_decay=0.0, rms_y=False, layers=1)


class RNNStepLM(nn.Module):
    def __init__(self, kind="gru", D=256, e_in=32, vocab=256, rms_y=False, layers=1):
        super().__init__()
        self.kind, self.D, self.e_in, self.rms_y = kind, int(D), int(e_in), bool(rms_y)
        self.layers = int(layers)
        self.emb = nn.Embedding(vocab, self.e_in)
        if kind == "gru":
            self.rnn = nn.GRU(self.e_in, self.D, num_layers=self.layers, batch_first=True)
        else:
            self.rnn = nn.LSTM(self.e_in, self.D, num_layers=self.layers, batch_first=True)
        if self.rms_y:
            self.gamma = nn.Parameter(torch.ones(self.D))
        self.head = nn.Linear(self.D, vocab, bias=True)

    def params(self):
        gates = 3 if self.kind == "gru" else 4
        p = 256 * self.e_in
        p += gates * (self.e_in * self.D + self.D * self.D + 2 * self.D)
        p += (self.layers - 1) * gates * (2 * self.D * self.D + 2 * self.D)
        if self.rms_y:
            p += self.D
        p += self.D * 256 + 256
        return p

    def mac_per_token(self):
        gates = 3 if self.kind == "gru" else 4
        return gates * (self.e_in * self.D + self.layers * self.D * self.D) + self.D * 256

    def forward(self, tokens):
        y, _ = self.rnn(self.emb(tokens))
        if self.rms_y:
            y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.gamma
        return self.head(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = CONFIGS
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in CONFIGS if c[0] in wanted]
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    for name, kw in configs:
        cfg = dict(DEFAULTS); cfg.update(kw)
        tag = f"rnn_budget_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("val_bpc") is not None:
                continue
        t0 = time.time(); print(f"=== {name} start ===", flush=True)
        try:
            torch.manual_seed(cfg["seed"])
            m = RNNStepLM(kind=cfg["kind"], D=cfg["D"], e_in=cfg["e_in"],
                          rms_y=cfg.get("rms_y", False), layers=cfg.get("layers", 1)).to(device)
            actual = sum(p.numel() for p in m.parameters())
            assert actual == m.params(), (actual, m.params())
            assert m.params() <= 298368 and m.mac_per_token() <= 294912, (m.params(), m.mac_per_token())
            m = train_model_fast(m, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=1.0, verbose=True,
                                 log_every=500, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
            va = evaluate(m, data["val"], cfg["batch"], cfg["seq"], device)
            te = evaluate(m, data["test"], cfg["batch"], cfg["seq"], device)
            rec = {"study": "rnn_budget_v1", "name": name, "tag": tag, **cfg,
                   "trainer": "cuda_graph_v1", "params": m.params(),
                   "mac_per_token_approx": m.mac_per_token(),
                   "within_target_params": bool(m.params() <= 298368),
                   "within_target_mac": bool(m.mac_per_token() <= 294912),
                   "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
                   "wall_seconds": time.time() - t0, "device": str(device), "error": None,
                   "limits": "Derived GRU/LSTM byte step-LM baseline; NOT Original ARC; single seed; 2k-step short-horizon comparison."}
        except Exception as exc:
            rec = {"study": "rnn_budget_v1", "name": name, "tag": tag, **cfg,
                   "params": None, "mac_per_token_approx": None, "val_bpc": None,
                   "test_bpc": None, "wall_seconds": time.time() - t0,
                   "device": str(device), "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']} test={rec['test_bpc']} params={rec['params']} mac={rec['mac_per_token_approx']} err={rec['error']} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
