"""Compliant Original-ARC world model v4: two-step video prediction (frames t+1 and t+2).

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
N_POS, N_DIR, WIDTH, STEPS, BUDGET, BATCH, SEED = 64, 4, 96, 128, 2000, 32, 0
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
            nr2, nc2, dr2, dc2 = nr, nc, dr, dc
            if nr2 + dr2 < 0 or nr2 + dr2 >= SIZE:
                dr2 = -dr2
            if nc2 + dc2 < 0 or nc2 + dc2 >= SIZE:
                dc2 = -dc2
            frame = np.full(2 * SIZE * SIZE, -1.0)
            frame[nr * SIZE + nc] = 1.0
            frame[SIZE * SIZE + (nr + dr2) * SIZE + (nc + dc2)] = 1.0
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
    states, frames = make_dataset()
    x_all = encode(states)
    times = np.arange(STEPS)
    invvar = np.ones(STEPS)
    params = {"w": initial_w(WIDTH, SEED), "c": np.zeros((WIDTH, 8))}
    opt = Adam(1e-3)
    rng = np.random.default_rng(SEED + 1)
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
    half = SIZE * SIZE
    f1_acc = float(np.mean(bits[:, :half] == target[:, :half]))
    f2_acc = float(np.mean(bits[:, half:] == target[:, half:]))
    f1_exact = float(np.mean(np.all(bits[:, :half] == target[:, :half], axis=1)))
    f2_exact = float(np.mean(np.all(bits[:, half:] == target[:, half:], axis=1)))
    cur_frame = np.full_like(target, -1.0)
    cur_frame[np.arange(len(idx)), states[idx, 0]] = 1.0
    persist_pixel = float(np.mean(cur_frame[:, :half] == target[:, :half]))
    persist_exact = float(np.mean(np.all(cur_frame[:, :half] == target[:, :half], axis=1)))
    persist2_pixel = float(np.mean(cur_frame[:, :half] == target[:, half:]))
    persist2_exact = float(np.mean(np.all(cur_frame[:, :half] == target[:, half:], axis=1)))
    rec = {
        "study": "arc_world_v4", "kind": "original_ARC_only_world_model_next_frame",
        "width": WIDTH, "steps": STEPS, "steps_budget": BUDGET, "lr": 1e-3, "seed": SEED,
        "params": int(WIDTH * WIDTH + WIDTH * 8),
        "n_pairs": int(len(x_all)),
        "pixel_acc": pixel_acc, "exact_frame_rate": exact,
        "frame1_pixel_acc": f1_acc, "frame2_pixel_acc": f2_acc,
        "frame1_exact_rate": f1_exact, "frame2_exact_rate": f2_exact,
        "persistence_pixel_acc": persist_pixel, "persistence_exact_frame_rate": persist_exact,
        "persistence2_pixel_acc": persist2_pixel, "persistence2_exact_frame_rate": persist2_exact,
        "beats_persistence_pixels": bool(f1_acc > persist_pixel),
        "beats_persistence_exact": bool(f1_exact > persist_exact),
        "beats_persistence2_pixels": bool(f2_acc > persist2_pixel),
        "beats_persistence2_exact": bool(f2_exact > persist2_exact),
        "wall_seconds": time.time() - t0,
        "limits": "Original ARC only; synthetic 8x8 moving dot with reflection, 64x4 fixed input code, 64 readout times, W+c only, 2,000 steps; deterministic world, no stochastic sampling; tiny proxy only.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "arc_world_v4.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("frame1_pixel_acc", "frame1_exact_rate", "persistence_pixel_acc", "persistence_exact_frame_rate", "frame2_pixel_acc", "frame2_exact_rate", "persistence2_pixel_acc", "persistence2_exact_frame_rate", "params")}, indent=2), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
