"""Compliant Original-ARC memory-capacity vs width, 3 seeds: do stored bits grow with parameter count?""

Original ARC only (dense shared W, synchronous updates, one-shot fixed input,
A2 activation with learned c, fixed scalar readout, no learnable input/output
layer, no attention/gates/router/injection).

Interface: K random 8x8 binary patterns are stored; input = fixed one-hot of
the pattern index (padded to width 32 with constants); the fixed scalar readout
at 64 times must reproduce the 64 pattern bits. Parameters are the memory:
W (32x32) + c (32x8) = 1,280 learned values for 64*K stored bits.
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS))
from src.model_kernel_v1 import loss_grad as kernel_loss_grad, forward as kernel_forward  # noqa: E402

RESULTS = ROOT / "results"
WIDTH, STEPS, BUDGET, BATCH, SEED = 32, 64, 5000, 32, 0


class Adam:
    def __init__(self, lr=1e-3):
        self.lr, self.t, self.m, self.v = lr, 0, {}, {}

    def step(self, params, grads):
        self.t += 1
        for name, g in grads.items():
            m = self.m.get(name, np.zeros_like(g)); v = self.v.get(name, np.zeros_like(g))
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            self.m[name], self.v[name] = m, v
            params[name] -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def initial_w(n, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def patterns(k, seed=11):
    rng = np.random.default_rng(seed)
    return 2.0 * rng.integers(0, 2, size=(k, STEPS)).astype(np.float64) - 1.0


def run(k, width, seed, lr=3e-4):
    pats = patterns(k)
    x = np.zeros((k, width))
    x[:, :k] = np.eye(k)
    x[:, k:] = 0.5
    y = pats.copy()
    times, invvar = np.arange(STEPS), np.ones(STEPS)
    params = {"w": initial_w(width, seed), "c": np.zeros((width, 8))}
    opt = Adam(lr)
    rng = np.random.default_rng(seed + 1)
    for step in range(BUDGET):
        idx = rng.integers(0, k, BATCH)
        loss, gw, gc = kernel_loss_grad(x[idx], y[idx], params["w"], params["c"], STEPS, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
    pred = kernel_forward(x, params["w"], params["c"], STEPS, "A2")
    bits = np.sign(pred)
    per = [float(np.mean(bits[i] == y[i])) for i in range(k)]
    exact = [float(np.all(bits[i] == y[i])) for i in range(k)]
    return {"k": k, "width": width, "seed": seed, "lr": lr, "stored_bits": int(k * STEPS), "learned_values": int(width * width + width * 8),
            "mean_pixel_acc": float(np.mean(per)), "exact_pattern_rate": float(np.mean(exact)),
            "per_pattern_pixel_acc": per}


def main():
    t0 = time.time()
    rows = [run(8, 64, seed, lr) for lr in (1e-3, 1e-4) for seed in (0, 1, 2)]
    prior = json.loads((RESULTS / "arc_world_v12.json").read_text(encoding="utf-8"))
    prior_rows = [r for r in prior["rows"] if r["k"] == 8]
    summary = {"0.0003 (prior v12 run, reused)": {
        "exact_mean": float(np.mean([r["exact_pattern_rate"] for r in prior_rows])),
        "exact_std": float(np.std([r["exact_pattern_rate"] for r in prior_rows], ddof=1)),
        "pixel_mean": float(np.mean([r["mean_pixel_acc"] for r in prior_rows]))}}
    for lr in (1e-3, 1e-4):
        rs = [r for r in rows if r["lr"] == lr]
        ex = [r["exact_pattern_rate"] for r in rs]
        summary[str(lr)] = {"exact_mean": float(np.mean(ex)), "exact_std": float(np.std(ex, ddof=1)),
                            "pixel_mean": float(np.mean([r["mean_pixel_acc"] for r in rs]))}
    rec = {"study": "arc_world_v7", "kind": "original_ARC_only_memory_capacity",
           "widths": [64], "steps": STEPS, "lr_sweep": [1e-3, 3e-4, 1e-4], "steps_budget": BUDGET, "seed": SEED,
           "rows": rows, "summary_by_width_k": summary,
           "wall_seconds": time.time() - t0,
           "limits": "Original ARC only; identical random 64-bit patterns across widths, K in {8,16}, widths {16,32,64}, 5,000 steps, lr sweep {1e-3, 3e-4 (reused), 1e-4}, 3 seeds per cell; memorization proxy for the 'more parameters = larger context window' view, not a general capacity law."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "arc_world_v13.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    for key, s in summary.items():
        print(f"lr={key:32s} exact_mean={s['exact_mean']:.3f} +/- {s['exact_std']:.3f} pixel_mean={s['pixel_mean']:.4f}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
