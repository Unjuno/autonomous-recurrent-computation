"""CUDA-graph fast training loop for tiny recurrent step-LMs (derived tooling).

Eager step-LM training at D~300 is dominated by Python/CUDA launch overhead
(~300 ms/step for ~3 ms of GPU work). A manually captured CUDA graph of
(forward, backward, grad-clip, Adam update) replays in ~20 ms/step, with the
same batch stream and cosine LR schedule as the eager loops.

Requirements: CUDA device; Adam hyperparams beta1=0.9, beta2=0.999, eps=1e-8,
weight_decay=0 (matches torch.optim.Adam used in all exploratory runs).
"""
from __future__ import annotations
import copy
import math
import time
import torch
import torch.nn.functional as F

from arc_lm_v1 import batched


def _manual_adam_step(params, ms, vs, step_t, lr_t, beta1, beta2, eps,
                      weight_decay=0.0, emas=None, ema_decay=0.0):
    step_t.add_(1.0)
    bc1 = 1.0 - beta1 ** step_t
    bc2 = 1.0 - beta2 ** step_t
    denom_bc2 = torch.sqrt(bc2)
    step_scale = lr_t / bc1
    wd_scale = 1.0 - lr_t * weight_decay
    for i, (p, m, v) in enumerate(zip(params, ms, vs)):
        g = p.grad
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
        denom = v.sqrt() / denom_bc2 + eps
        upd = (m / denom) * step_scale
        if weight_decay > 0.0:
            p.mul_(wd_scale)
        p.sub_(upd)
        if emas is not None and ema_decay > 0.0:
            emas[i].mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)


def train_model_fast(model, data, steps, device, lr=0.0005, lr_min=0.00005,
                     batch=16, seq=64, seed=0, clip=1.0, verbose=True,
                     log_every=500, warmup=0, beta1=0.9, beta2=0.999, eps=1e-8,
                     weight_decay=0.0, ema_decay=0.0):
    """Train model with CUDA graph replay using the standard cosine schedule.

    The model must already be created and on `device`. Batch sampling uses
    torch.Generator(seed + 1) identical to the eager training functions.
    """
    if device.type != "cuda":
        raise ValueError("CUDA graph trainer requires a CUDA device")
    params = [p for p in model.parameters() if p.requires_grad]
    ms = [torch.zeros_like(p) for p in params]
    vs = [torch.zeros_like(p) for p in params]
    step_t = torch.zeros((), device=device, dtype=torch.float32)
    lr_t = torch.zeros((), device=device, dtype=torch.float32)
    clip_t = torch.tensor(float(clip), device=device)

    # static input buffers
    sx = torch.zeros((batch, seq), dtype=torch.long, device=device)
    sy = torch.zeros((batch, seq), dtype=torch.long, device=device)
    emas = [p.detach().clone() for p in params] if ema_decay > 0 else None

    def zero_grads():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            else:
                p.grad.zero_()

    def clip_grads():
        if clip <= 0:
            return
        sq = None
        for p in params:
            s = p.grad.pow(2).sum()
            sq = s if sq is None else sq + s
        coef = torch.clamp(clip_t / (torch.sqrt(sq) + 1e-6), max=1.0)
        for p in params:
            p.grad.mul_(coef)

    def forward_loss():
        logits = model(sx)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), sy.reshape(-1))

    # warmup on side stream, then restore initial state so warmup is not counted
    saved = copy.deepcopy(model.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            zero_grads()
            loss = forward_loss()
            loss.backward()
            clip_grads()
            with torch.no_grad():
                _manual_adam_step(params, ms, vs, step_t, lr_t, beta1, beta2, eps,
                                  weight_decay=weight_decay)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    model.load_state_dict(saved)
    for m, v in zip(ms, vs):
        m.zero_()
        v.zero_()
    step_t.zero_()
    zero_grads()
    if emas is not None:
        for e, p in zip(emas, params):
            e.copy_(p)

    # capture the full training step
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        zero_grads()
        # call via local closure: all tensor ops are recorded statically
        logits = model(sx)
        gloss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), sy.reshape(-1))
        gloss.backward()
        clip_grads()
        with torch.no_grad():
            _manual_adam_step(params, ms, vs, step_t, lr_t, beta1, beta2, eps,
                              weight_decay=weight_decay, emas=emas, ema_decay=ema_decay)
    torch.cuda.synchronize()

    rng = torch.Generator().manual_seed(int(seed) + 1)
    data_cpu = data["train"]
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        if warmup > 0 and step < warmup:
            cur_lr *= (step + 1) / warmup
        # same batch sampling as arc_lm_v1.batched (on CPU side)
        ix = torch.randint(len(data_cpu) - seq - 1, (batch,), generator=rng)
        x = torch.stack([data_cpu[i:i + seq] for i in ix])
        y = torch.stack([data_cpu[i + 1:i + seq + 1] for i in ix])
        sx.copy_(x)
        sy.copy_(y)
        lr_t.fill_(float(cur_lr))
        g.replay()
        if verbose and ((step + 1) % log_every == 0 or step == 0):
            torch.cuda.synchronize()
            print(f"graph step {step + 1}/{steps} loss {float(gloss):.4f} "
                  f"lr {cur_lr:.2g}", flush=True)
    torch.cuda.synchronize()
    if emas is not None:
        with torch.no_grad():
            for p, e in zip(params, emas):
                p.copy_(e)
    return model
