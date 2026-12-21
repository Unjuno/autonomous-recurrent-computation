"""Compliant Original-ARC stochastic image generator v5 (input-noise sampling sweep).

Original ARC only: one dense W shared over all steps, synchronous updates,
one-shot fixed input, original A2 activation (phi0 + learned spline c), fixed
scalar readout (h[12]-h[13])/sqrt(2), no learnable input/output layer, no
attention/gates/router, no injection into intermediate states.

Interface (analysis-side, fixed): the class is a fixed one-hot input code; the
fixed scalar readout is read at 64 distinct times and each scalar is trained
toward one pixel of the 8x8 image (+1 = on, -1 = off). Sampling = run the
recurrence for a class code and threshold the 64 readouts.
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
CLASSES = ("circle", "square", "triangle", "cross")
SIZE = 8


def shape(cls):
    img = np.zeros((SIZE, SIZE))
    for i in range(SIZE):
        for j in range(SIZE):
            if cls == "circle":
                on = (i - 3.5) ** 2 + (j - 3.5) ** 2 <= 7.0
            elif cls == "square":
                on = 2 <= i <= 5 and 2 <= j <= 5 and (i in (2, 5) or j in (2, 5))
            elif cls == "triangle":
                on = i >= 2 and abs(j - 3.5) <= (i - 1) / 2 + 0.1 and i <= 5
            else:  # cross
                on = (i == 3 or i == 4 or j == 3 or j == 4) and 1 <= i <= 6 and 1 <= j <= 6
            img[i, j] = 1.0 if on else 0.0
    return img.reshape(-1)


def make_inputs(width, n_per_class=256):
    xs, ys, labels = [], [], []
    for k, cls in enumerate(CLASSES):
        x = np.zeros((n_per_class, width))
        x[:, k] = 1.0
        x[:, len(CLASSES):] = 0.5
        xs.append(x)
        ys.append(np.tile(2.0 * shape(cls) - 1.0, (n_per_class, 1)))
        labels += [k] * n_per_class
    return np.concatenate(xs), np.concatenate(ys), np.array(labels)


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


def render(bits):
    img = (bits.reshape(SIZE, SIZE) > 0)
    return "\n".join("".join("#" if v else "." for v in row) for row in img)


def train(x_all, y_all, width, steps, steps_budget, batch, seed, noise_sigma):
    times = np.arange(steps)
    invvar = np.ones(steps)
    params = {"w": initial_w(width, seed), "c": np.zeros((width, 8))}
    opt = Adam(1e-3)
    rng = np.random.default_rng(seed + 1)
    for step in range(steps_budget):
        idx = rng.integers(0, len(x_all), batch)
        xb = x_all[idx]
        if noise_sigma > 0:
            xb = xb + noise_sigma * rng.normal(size=xb.shape)
        loss, gw, gc = kernel_loss_grad(xb, y_all[idx], params["w"], params["c"], steps, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
        if (step + 1) % 1000 == 0 or step == 0:
            print(f"train noise={noise_sigma} step {step + 1}/{steps_budget} mse {float(loss):.4f}", flush=True)
    return params


def evaluate_model(params, width, steps, sample_sigma, n_samples=64, seed=99):
    rng = np.random.default_rng(seed)
    out = {}
    for k, cls in enumerate(CLASSES):
        target = 2.0 * shape(cls) - 1.0
        x = np.zeros((n_samples, width)); x[:, k] = 1.0; x[:, len(CLASSES):] = 0.5
        if sample_sigma > 0:
            x = x + sample_sigma * rng.normal(size=x.shape)
        pred = kernel_forward(x, params["w"], params["c"], steps, "A2")
        bits = np.sign(pred)
        acc = float(np.mean(bits == target[None, :]))
        exact = float(np.mean(np.all(bits == target[None, :], axis=1)))
        uniq = len({tuple((bits[i] > 0).astype(int)) for i in range(n_samples)})
        hamming = float(np.mean([np.mean(bits[i] != bits[j]) for i in range(n_samples) for j in range(i + 1, n_samples)]))
        out[cls] = {"pixel_acc": acc, "exact_image_rate": exact,
                    "unique_images": uniq, "unique_frac": uniq / n_samples, "mean_pairwise_hamming": hamming}
    return {"mean_pixel_acc": float(np.mean([v["pixel_acc"] for v in out.values()])),
            "mean_exact_rate": float(np.mean([v["exact_image_rate"] for v in out.values()])),
            "mean_unique_frac": float(np.mean([v["unique_frac"] for v in out.values()])),
            "mean_pairwise_hamming": float(np.mean([v["mean_pairwise_hamming"] for v in out.values()])),
            "per_class": out}


def main():
    width, steps, steps_budget, batch, seed = 16, 64, 2000, 32, 0
    x_all, y_all, labels = make_inputs(width)
    t0 = time.time()
    models = {}
    for name, noise in (("deterministic", 0.0), ("noisy_0.10", 0.10)):
        models[name] = train(x_all, y_all, width, steps, steps_budget, batch, seed, noise)
    sweep = {}
    for name, params in models.items():
        sweep[name] = {}
        for s in (0.0, 0.05, 0.1, 0.2):
            sweep[name][f"sample_sigma_{s}"] = evaluate_model(params, width, steps, s)
    rec = {
        "study": "arc_world_v5", "kind": "original_ARC_only_stochastic_generator",
        "width": width, "steps": steps, "steps_budget": steps_budget, "lr": 1e-3, "seed": seed,
        "params": int(width * width + width * 8), "classes": list(CLASSES),
        "training_noise": {"deterministic": 0.0, "noisy_0.10": 0.10},
        "sweep": sweep,
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only; tiny synthetic 8x8 binary shapes, 4 classes, 64 readout times, input-noise sampling (fixed input transform, no new parameters), W+c only; 64 samples per class; not a general image model, no language/circuit/final-target claim.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "arc_world_v5.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    for name in sweep:
        print(name, json.dumps({k: {m: round(v[m], 4) for m in ("mean_pixel_acc", "mean_exact_rate", "mean_unique_frac", "mean_pairwise_hamming")} for k, v in sweep[name].items()}, indent=1), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
