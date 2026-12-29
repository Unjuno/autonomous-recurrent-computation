"""Synthetic copy mechanism diagnostic (derived; NOT Original ARC).

Sequence length 64: first 32 symbols uniform in [0,32), next 32 repeat them.
Train next-token CE only on the copy segment (positions 31..62 predicting
x[32..63]) for 2k steps batch16, evaluate greedy accuracy on 32 held-out batches.
Compares K2_M2_D315 (graph trainer, cosine lr3e-3->3e-4, EMA0.99) with
TFTeacher d128 L2 ff256 ctx64 (AdamW lr1e-3 const, same as TF bytes baseline).
"""
from __future__ import annotations
import copy
import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import _manual_adam_step
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def make_batch(batch, device):
    r = torch.randint(0, 32, (batch, 32), device=device)
    return torch.cat([r, r], dim=1)


@torch.no_grad()
def eval_acc(model, device, batches=32, batch=16, seed=12345):
    g = torch.Generator().manual_seed(seed)
    correct, total = 0, 0
    model.eval()
    for _ in range(batches):
        r = torch.randint(0, 32, (batch, 32), generator=g).to(device)
        x = torch.cat([r, r], dim=1)
        logits = model(x)
        pred = logits[:, 31:63].argmax(-1)
        tgt = x[:, 32:64]
        correct += int((pred == tgt).sum())
        total += int(tgt.numel())
    model.train()
    return correct / total


def train_k2(data_vocab, device, steps=2000, seed=0):
    torch.manual_seed(seed)
    model = MultiMatrixStepLM(data_vocab, D=315, n_mats=2, inner_steps=2,
                              norm="rms", seed=seed, e_in=32).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    emas = [p.detach().clone() for p in params]
    step_t = torch.zeros((), device=device)
    lr_t = torch.zeros((), device=device)
    batch = 16
    sx = torch.zeros((batch, 64), dtype=torch.long, device=device)

    def zero_grads():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()

    clip_t = torch.tensor(1.0, device=device)

    def clip_grads():
        sq = None
        for p in params:
            s = p.grad.pow(2).sum()
            sq = s if sq is None else sq + s
        coef = torch.clamp(clip_t / (torch.sqrt(sq) + 1e-6), max=1.0)
        for p in params:
            p.grad.mul_(coef)

    def loss_fn():
        logits = model(sx)
        return F.cross_entropy(logits[:, 31:63].reshape(-1, data_vocab),
                               sx[:, 32:64].reshape(-1))

    # warmup on side stream then restore, like fast_graph_train_v1
    saved = copy.deepcopy(model.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            zero_grads(); loss = loss_fn(); loss.backward(); clip_grads()
            with torch.no_grad():
                _manual_adam_step(params, ms, vs, step_t, lr_t, 0.9, 0.999, 1e-8)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    model.load_state_dict(saved)
    for m in ms: m.zero_()
    for v in vs: v.zero_()
    for e, p in zip(emas, params): e.copy_(p)
    step_t.zero_()
    zero_grads()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        zero_grads()
        loss = loss_fn()
        loss.backward()
        clip_grads()
        with torch.no_grad():
            _manual_adam_step(params, ms, vs, step_t, lr_t, 0.9, 0.999, 1e-8,
                              emas=emas, ema_decay=0.99)
    t0 = time.time()
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur = 0.0003 + (0.003 - 0.0003) * 0.5 * (1.0 + math.cos(math.pi * frac))
        r = torch.randint(0, 32, (batch, 32), device=device)
        sx[:, :32].copy_(r)
        sx[:, 32:].copy_(r)
        lr_t.fill_(float(cur))
        g.replay()
        if (step + 1) % 500 == 0 or step == 0:
            torch.cuda.synchronize()
            print(f"K2 copy step {step+1}/{steps} loss {float(loss):.4f}", flush=True)
    torch.cuda.synchronize()
    with torch.no_grad():
        for p, e in zip(params, emas):
            p.copy_(e)
    acc = eval_acc(model, device)
    return acc, time.time() - t0, model


def train_tf(device, steps=2000, seed=0):
    torch.manual_seed(seed)
    model = TFTeacher(256, d=128, heads=4, layers=2, ff=256, ctx=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    t0 = time.time()
    for step in range(steps):
        x = make_batch(16, device)
        logits = model(x)
        loss = F.cross_entropy(logits[:, 31:63].reshape(-1, 256), x[:, 32:64].reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"TF copy step {step+1}/{steps} loss {float(loss):.4f}", flush=True)
    acc = eval_acc(model, device)
    return acc, time.time() - t0, model


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2-steps", type=int, default=2000)
    ap.add_argument("--tag", default="synthetic_copy_v1")
    args = ap.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    acc_k2, wall_k2, m_k2 = train_k2(256, device, steps=args.k2_steps)
    acc_tf, wall_tf, m_tf = train_tf(device)
    res = {
        "study": "synthetic_copy_v1", "task": "copy 32 symbols in seq64",
        "k2_steps": args.k2_steps,
        "eval": "greedy accuracy on copy segment positions 31..62 (32 held-out batches of 16)",
        "k2_m2_d315": {"params": m_k2.params(), "mac_per_token": m_k2.mac_per_token(),
                       "copy_accuracy": acc_k2, "wall_seconds": wall_k2},
        "tf_d128_L2_ff256": {"params": m_tf.params(), "copy_accuracy": acc_tf,
                             "wall_seconds": wall_tf},
        "limits": "Single seed synthetic diagnostic; teacher forcing; TF AdamW lr1e-3 constant vs K2 cosine+EMA; derived, NOT Original ARC.",
    }
    (RESULTS / f"{args.tag}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
