"""Compliant Original-ARC world model v2: next-frame prediction for a moving dot on 8x8.

Original ARC only (dense shared W, synchronous updates, one-shot fixed input,
A2 activation with learned c, fixed scalar readout, no learnable input/output
layer, no attention/gates/router/injection).

Fixed interface: input = one-hot(dot position 64) + one-hot(direction 4)
padded with constants to width 96; the fixed scalar readout is read at 64
distinct times, one per next-frame pixel (+1 on, -1 off). World dynamics:
the dot moves one cell per step and reflects at the borders.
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
SIZE = 8
N_POS, N_DIR, WIDTH, STEPS, BUDGET, BATCH, SEED = 64, 4, 96, 64, 2000, 32, 0
DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def make_dataset(n_traj=64, length=120, seed=7):
    rng = np.random.default_rng(seed)
    states, next_frames = [], []
    for _ in range(n_traj):
        pos = rng.integers(0, N_POS)
        d = rng.integers(0, N_DIR)
        r, c = divmod(int(pos), SIZE)
        dr, dc = DELTAS[int(d)]
        for _ in range(length):
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= SIZE:
                dr = -dr; nr = r + dr
            if nc < 0 or nc >= SIZE:
                dc = -dc; nc = c + dc
            d = DELTAS.index((dr, dc))
            states.append((r * SIZE + c, d))
            frame = np.full(SIZE * SIZE, -1.0)
            frame[nr * SIZE + nc] = 1.0
            next_frames.append(frame)
            r, c = nr, nc
    return np.array(states), np.array(next_frames)


def encode(states, width=WIDTH):
    x = np.zeros((len(states), width))
    rows = np.arange(len(states))
    x[rows, states[:, 0]] = 1.0
    x[rows, N_POS + states[:, 1]] = 1.0
    x[:, N_POS + N_DIR:] = 0.5
    return x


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


def main():
    rows = []
    for seed in (0, 1, 2):
        SEED_LOCAL = seed
        states, frames = make_dataset()
    x_all = encode(states)
    times = np.arange(STEPS)
    invvar = np.ones(STEPS)
    params = {"w": initial_w(WIDTH, SEED_LOCAL), "c": np.zeros((WIDTH, 8))}
    opt = Adam(1e-3)
    rng = np.random.default_rng(SEED_LOCAL + 1)
    t0 = time.time()
    for step in range(BUDGET):
        idx = rng.integers(0, len(x_all), BATCH)
        loss, gw, gc = kernel_loss_grad(x_all[idx], frames[idx], params["w"], params["c"], STEPS, times, invvar, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        gnorm = math.sqrt(float((gw * gw).sum() + (gc * gc).sum()))
        sc = min(1.0, 1.0 / max(gnorm, 1e-12))
        opt.step(params, {"w": gw * sc, "c": gc * sc})
        if (step + 1) % 500 == 0 or step == 0:
            print(f"step {step + 1}/{BUDGET} mse {float(loss):.4f}", flush=True)
    idx = rng.integers(0, len(x_all), 2048)
    pred = kernel_forward(x_all[idx], params["w"], params["c"], STEPS, "A2")
    bits = np.sign(pred)
    target = frames[idx]
    pixel_acc = float(np.mean(bits == target))
    exact = float(np.mean(np.all(bits == target, axis=1)))
    cur_frame = np.full_like(target, -1.0)
    cur_frame[np.arange(len(idx)), states[idx, 0]] = 1.0
    persist_pixel = float(np.mean(cur_frame == target))
    persist_exact = float(np.mean(np.all(cur_frame == target, axis=1)))
    rows.append({
        "seed": SEED_LOCAL,
        "pixel_acc": pixel_acc, "exact_frame_rate": exact,
        "persistence_pixel_acc": persist_pixel, "persistence_exact_frame_rate": persist_exact,
    })
    rec = {
        "study": "arc_world_v17", "kind": "original_ARC_only_world_model_next_frame",
        "width": WIDTH, "steps": STEPS, "steps_budget": BUDGET, "lr": 1e-3, "seed": SEED,
        "params": int(WIDTH * WIDTH + WIDTH * 8),
        "n_pairs": int(len(x_all)),
        "pixel_acc": pixel_acc, "exact_frame_rate": exact,
        "persistence_pixel_acc": persist_pixel, "persistence_exact_frame_rate": persist_exact,
        "beats_persistence_pixels": bool(pixel_acc > persist_pixel),
        "beats_persistence_exact": bool(exact > persist_exact),
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only; synthetic 8x8 moving dot with reflection, 64x4 fixed input code, 64 readout times, W+c only, 2,000 steps; deterministic world, no stochastic sampling; tiny proxy only.",
    }
    summary = {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
               for k in ("pixel_acc", "exact_frame_rate")}
    rec["rows"] = rows
    rec["summary_3seed"] = summary
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "arc_world_v17.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
