"""Byte-level step-loop LM distillation: student learns from a frozen teacher.

Derived architecture (not Original ARC). Teacher is a byte-level ARCStepLM loaded
from --teacher-ckpt; student is trained with CE + soft-target KD (temperature T,
alpha) plus optional cosine lr decay. Used for Phase 2 of TRAIN_THEN_COMPRESS_PLAN.
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_lm_v1 import batched, bpc, evaluate  # noqa: E402
from arc_step_lm_v1 import ARCStepLM, RESULTS  # noqa: E402
from arc_step_lm_bytes_v1 import load_bytes  # noqa: E402


def train_distill(data, teacher, steps, device, width, inner, lr, lr_min, batch, seq, seed,
                 temperature, alpha, feedback=1.0):
    torch.manual_seed(seed)
    student = ARCStepLM(data["vocab"], width=width, inner_steps=inner, seed=seed,
                        feedback=feedback).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    rng = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = cur_lr
        x, y = batched(data["train"], batch, seq, rng, device)
        s_logits = student(x)
        with torch.no_grad():
            t_logits = teacher(x)
        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y.reshape(-1))
        kl = F.kl_div(F.log_softmax(s_logits / temperature, dim=-1),
                      F.softmax(t_logits / temperature, dim=-1), reduction="batchmean") * (temperature * temperature)
        loss = (1.0 - alpha) * ce + alpha * kl
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if (step + 1) % 500 == 0 or step == 0:
            print(f"distill w={width} step {step + 1}/{steps} lr {cur_lr:.3g} loss {float(loss):.4f} ce {float(ce):.4f}", flush=True)
    return student


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-ckpt", type=str, required=True)
    ap.add_argument("--teacher-width", type=int, required=True)
    ap.add_argument("--teacher-inner", type=int, default=2)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--inner", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--lr-min", type=float, default=0.00005)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="enwik8_20m.txt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    t_load = time.time()
    data = load_bytes(HERE / "data" / args.data)
    load_s = time.time() - t_load
    teacher = ARCStepLM(data["vocab"], width=args.teacher_width, inner_steps=args.teacher_inner,
                        seed=args.seed, feedback=1.0).to(device)
    teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=device))
    teacher.eval()
    t0 = time.time()
    student = train_distill(data, teacher, args.steps, device, args.width, args.inner, args.lr, args.lr_min,
                           args.batch, args.seq, args.seed, args.temperature, args.alpha)
    va = evaluate(student, data["val"], args.batch, args.seq, device)
    te = evaluate(student, data["test"], args.batch, args.seq, device)
    tag = args.tag or f"stepLM_bytes_distill_t{args.teacher_width}_s{args.width}_{args.steps}_s{args.seed}"
    rec = {"study": "arc_step_lm_bytes_distill_v1", "tag": tag, "vocab": 256, "data": args.data,
           "teacher_width": args.teacher_width, "teacher_inner": args.teacher_inner,
           "student_width": args.width, "student_inner": args.inner, "steps": args.steps,
           "seq": args.seq, "lr": args.lr, "lr_min": args.lr_min, "temperature": args.temperature,
           "alpha": args.alpha, "seed": args.seed, "params": student.params(),
           "val_ce": va, "val_bpc": bpc(va), "test_ce": te, "test_bpc": bpc(te),
           "wall_seconds": time.time() - t0, "data_load_seconds": load_s, "device": str(device),
           "limits": "Derived architecture (learnable embedding/decoder; output feedback); distillation from frozen teacher; single seed; not Original ARC, not a frontier claim."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    if args.save:
        torch.save(student.state_dict(), args.save)
        print(f"saved checkpoint to {args.save}", flush=True)
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
PY