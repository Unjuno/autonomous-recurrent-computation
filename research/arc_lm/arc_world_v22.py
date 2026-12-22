"""Compliant Original-ARC image generator v1 (8x8 binary images, 64 readout times).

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


def main():
    width, steps, batch = 16, 64, 32
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    steps_budget = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    x_all, y_all, labels = make_inputs(width)
    times = np.arange(steps)
    invvar = np.ones(steps)
    w = initial_w(width, seed)
    c = np.zeros((width, 8))
    params = {"w": w, "c": c}
    opt = Adam(1e-3)
    rng = np.random.default_rng(seed + 1)
    t0 = time.time()
    for step in range(steps_budget):
        idx = rng.integers(0, len(x_all), batch)
        loss, gw, gc = kernel_loss_grad(x_all[idx], y_all[idx], params["w"], params["c"], steps, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
        if (step + 1) % 500 == 0 or step == 0:
            print(f"step {step + 1}/{steps_budget} mse {float(loss):.4f}", flush=True)
    per_class, samples = {}, {}
    for k, cls in enumerate(CLASSES):
        x = np.zeros((16, width)); x[:, k] = 1.0; x[:, len(CLASSES):] = 0.5
        pred = kernel_forward(x, params["w"], params["c"], steps, "A2")
        bits = np.sign(pred)
        target = 2.0 * shape(cls) - 1.0
        acc = float(np.mean(bits == target[None, :]))
        exact = float(np.mean(np.all(bits == target[None, :], axis=1)))
        per_class[cls] = {"pixel_acc": acc, "exact_image_rate": exact}
        samples[cls] = render(bits[0])
    rec = {
        "study": "arc_world_v22", "kind": "original_ARC_only_image_generator",
        "width": width, "steps": steps, "steps_budget": steps_budget, "lr": 1e-3, "seed": seed,
        "params": int(width * width + width * 8), "classes": list(CLASSES),
        "mean_pixel_acc": float(np.mean([v["pixel_acc"] for v in per_class.values()])),
        "per_class": per_class, "samples": samples,
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only; tiny synthetic 8x8 binary shapes, 4 classes, 64 readout times, deterministic class-to-image mapping (memorization of 4 images), W+c only; not a general image model, no stochastic sampling, no language/circuit/final-target claim.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"arc_world_v22_s{seed}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("mean_pixel_acc", "per_class", "params")}, indent=2), flush=True)
    for cls, art in samples.items():
        print(f"--- {cls} ---\n{art}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
