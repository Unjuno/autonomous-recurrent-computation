"""Synthetic mechanism diagnostics: copy32 and associative recall (recall8).

Tasks (seq length 64, token vocab 256, symbols 0..31):
- copy32: first 32 random symbols in [0,32), next 32 repeat; loss on positions 31..62.
- recall8: positions 0..15 = 8 (key,value) pairs with distinct keys in [0,16),
  values in [16,32); positions 16..31 = 8 (query key, answer value) pairs using
  the same keys in random order; loss/accuracy on the 8 answer positions
  (predict value from query key). Positions 32..63 random filler.

Compares K2_M2_D315, hybrid fixed-window attention W=32 D310, TF d128 L2 ff256.
Derived diagnostics only; NOT Original ARC.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from hybrid_attn_step_lm_v1 import HybridAttnStepLM
from fast_graph_train_v1 import _manual_adam_step
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def make_batch_cpu(task, batch, gen):
    if task == "copy32":
        r = torch.randint(0, 32, (batch, 32), generator=gen)
        return torch.cat([r, r], dim=1)
    if task == "recall8":
        out = torch.randint(0, 32, (batch, 64), generator=gen)
        for b in range(batch):
            keys = torch.randperm(16, generator=gen)[:8]
            vals = torch.randint(16, 32, (8,), generator=gen)
            out[b, 0:16:2] = keys
            out[b, 1:16:2] = vals
            qperm = torch.randperm(8, generator=gen)
            qk = keys[qperm]
            qv = vals[qperm]
            out[b, 16:32:2] = qk
            out[b, 17:32:2] = qv
        return out
    raise ValueError(task)


def loss_slices(task, logits, x):
    if task == "copy32":
        return logits[:, 31:63].reshape(-1, 256), x[:, 32:64].reshape(-1)
    if task == "recall8":
        return logits[:, 16:32:2].reshape(-1, 256), x[:, 17:32:2].reshape(-1)
    raise ValueError(task)


@torch.no_grad()
def eval_acc(model, task, device, batches=32, batch=16, seed=12345):
    g = torch.Generator().manual_seed(seed)
    model.eval()
    correct, total = 0, 0
    for _ in range(batches):
        x = make_batch_cpu(task, batch, g).to(device)
        logits = model(x)
        l, t = loss_slices(task, logits, x)
        pred = l.argmax(-1)
        correct += int((pred == t).sum())
        total += int(t.numel())
    model.train()
    return correct / total


def build_model(kind, device, seed=0):
    torch.manual_seed(seed)
    if kind == "k2":
        return MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                                 seed=seed, e_in=32).to(device)
    if kind == "hybrid_w32":
        return HybridAttnStepLM(256, D=310, n_mats=2, inner_steps=2, e_in=32,
                                attn_da=16, window=32, seed=seed).to(device)
    if kind == "tf128":
        return TFTeacher(256, d=128, heads=4, layers=2, ff=256, ctx=64).to(device)
    raise ValueError(kind)


def train_graph(model, task, device, steps=2000, lr_hi=0.003, lr_lo=0.0003,
                seed=0, ema_decay=0.99):
    params = [p for p in model.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    emas = [p.detach().clone() for p in params]
    step_t = torch.zeros((), device=device)
    lr_t = torch.zeros((), device=device)
    clip_t = torch.tensor(1.0, device=device)
    batch = 16
    sx = torch.zeros((batch, 64), dtype=torch.long, device=device)

    def zero_grads():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()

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
        l, t = loss_slices(task, logits, sx)
        return F.cross_entropy(l, t)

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
                              emas=emas, ema_decay=ema_decay)
    data_gen = torch.Generator().manual_seed(seed + 1)
    t0 = time.time()
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur = lr_lo + (lr_hi - lr_lo) * 0.5 * (1.0 + math.cos(math.pi * frac))
        xb = make_batch_cpu(task, batch, data_gen).to(device)
        sx.copy_(xb)
        lr_t.fill_(float(cur))
        g.replay()
        if (step + 1) % 500 == 0 or step == 0:
            torch.cuda.synchronize()
            print(f"{task} graph step {step+1}/{steps} loss {float(loss):.4f}", flush=True)
    torch.cuda.synchronize()
    with torch.no_grad():
        for p, e in zip(params, emas):
            p.copy_(e)
    acc = eval_acc(model, task, device)
    return acc, time.time() - t0


def train_tf(model, task, device, steps=2000, seed=0):
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    data_gen = torch.Generator().manual_seed(seed + 1)
    t0 = time.time()
    for step in range(steps):
        x = make_batch_cpu(task, 16, data_gen).to(device)
        l, t = loss_slices(task, model(x), x)
        loss = F.cross_entropy(l, t)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"{task} TF step {step+1}/{steps} loss {float(loss):.4f}", flush=True)
    acc = eval_acc(model, task, device)
    return acc, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    configs = []
    for task in ("copy32", "recall8"):
        for kind in ("k2", "hybrid_w32", "tf128"):
            name = f"{task}_{kind}"
            if args.only and name not in set(args.only.split(",")):
                continue
            configs.append((name, task, kind))
    device = torch.device("cuda")
    torch.set_num_threads(4)
    for name, task, kind in configs:
        tag = f"synthetic_tasks_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists():
            prev = json.loads(out.read_text(encoding="utf-8"))
            if prev.get("accuracy") is not None:
                continue
        print(f"=== {name} start ===", flush=True)
        try:
            m = build_model(kind, device)
            if kind == "tf128":
                acc, wall = train_tf(m, task, device, steps=2000)
            else:
                acc, wall = train_graph(m, task, device, steps=2000)
            rec = {"study": "synthetic_tasks_v1", "name": name, "task": task,
                   "model": kind, "params": m.params(), "steps": 2000,
                   "accuracy": acc, "wall_seconds": wall, "error": None,
                   "eval": "greedy accuracy on answer positions, 32 held-out batches of 16",
                   "limits": "Single seed synthetic diagnostic; teacher forcing; TF AdamW lr1e-3 const vs graph models cosine+EMA; derived, NOT Original ARC."}
        except Exception as exc:
            rec = {"study": "synthetic_tasks_v1", "name": name, "task": task,
                   "model": kind, "params": None, "steps": 2000, "accuracy": None,
                   "wall_seconds": None, "error": repr(exc)}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done acc={rec['accuracy']} err={rec['error']} ===", flush=True)


if __name__ == "__main__":
    main()
