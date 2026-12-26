"""Zero-learning checks for the phase-synchronization / multi-memory ARC hypothesis.

Checks the mathematical claims on the fixed Original-ARC activation and width>=14
dynamical system: central-interval identities, rotation powers, exact rotation
embedding via opposite-sign pairs, L-position multi-memory ring with simultaneous
squares, lcm combination schedule, frequency mixing, and multiplication from squares.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import activation  # noqa: E402

OUT = Path(__file__).resolve().parent / "theory_check_results.json"
checks = []


def record(name, value, passed, detail=""):
    checks.append({"name": name, "value": value, "pass": bool(passed), "detail": detail})
    print(("PASS" if passed else "FAIL"), name, value, detail)


def central_identity(z):
    h, _ = activation(z)
    hm, _ = activation(-z)
    return float(np.max(np.abs((h - hm) - 2 * z))), float(np.max(np.abs((h + hm) - z * z)))


def main():
    # 1. activation identities in the central interval
    z = np.linspace(-0.5, 0.5, 4001)
    d_err, s_err = central_identity(z)
    record("central_difference_identity_max_err", d_err, d_err < 1e-14)
    record("central_sum_identity_max_err", s_err, s_err < 1e-14)

    # 2. linear rotation matrix powers and periods
    rot = {}
    for deg in (90, 60, 45, 30, 15, 1):
        th = math.radians(deg)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        T = round(360 / deg)
        err_pow = 0.0
        for t in range(T + 1):
            Rt = np.array([[math.cos(t * th), -math.sin(t * th)], [math.sin(t * th), math.cos(t * th)]])
            err_pow = max(err_pow, float(np.max(np.abs(np.linalg.matrix_power(R, t) - Rt))))
        err_period = float(np.max(np.abs(np.linalg.matrix_power(R, T) - np.eye(2))))
        rot[deg] = {"T": T, "power_err": err_pow, "return_err": err_period}
    record("rotation_power_and_period", rot,
           all(v["power_err"] < 1e-14 and v["return_err"] < 1e-14 for v in rot.values()))

    # 3. exact 2D rotation embedded in nonlinear ARC via opposite-sign pairs (width 14)
    theta = math.pi / 4
    c, s = math.cos(theta), math.sin(theta)
    W = np.zeros((14, 14))
    # pair X=(0,1), pair Y=(2,3); half-diff x=(h0-h1)/2, y=(h2-h3)/2
    # z0 = c*x - s*y, z1 = -z0, z2 = s*x + c*y, z3 = -z2
    W[0, 0] += c / 2; W[0, 1] -= c / 2; W[0, 2] -= s / 2; W[0, 3] += s / 2
    W[1, 0] -= c / 2; W[1, 1] += c / 2; W[1, 2] += s / 2; W[1, 3] -= s / 2
    W[2, 0] += s / 2; W[2, 1] -= s / 2; W[2, 2] += c / 2; W[2, 3] -= c / 2
    W[3, 0] -= s / 2; W[3, 1] += s / 2; W[3, 2] -= c / 2; W[3, 3] += c / 2
    x, y = 0.2, -0.15
    h = np.zeros(14)
    h[0], h[1], h[2], h[3] = x, -x, y, -y
    rot_err = 0.0
    max_pre = 0.0
    for t in range(0, 17):
        # verify current half-differences against exact rotation of (x,y)
        vx = (h[0] - h[1]) / 2
        vy = (h[2] - h[3]) / 2
        ex = x * math.cos(t * theta) - y * math.sin(t * theta)
        ey = x * math.sin(t * theta) + y * math.cos(t * theta)
        rot_err = max(rot_err, abs(vx - ex), abs(vy - ey))
        zpre = h @ W.T
        max_pre = max(max_pre, float(np.max(np.abs(zpre[:4]))))
        h, _ = activation(zpre)
    record("nonlinear_arc_rotation_loop_err", rot_err, rot_err < 1e-14 and max_pre <= 0.5,
           f"max_pre={max_pre:.4f}")

    # 4. L=8 multi-memory ring, K=1,4,8 signals, state pairs on width 28 (readout coords 12,13 unused)
    L = 8
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (14, 15), (16, 17)]
    Wr = np.zeros((28, 28))
    for i in range(L):
        p, q = pairs[i]
        np_, nq_ = pairs[(i + 1) % L]
        Wr[np_, p] += 0.5; Wr[np_, q] -= 0.5
        Wr[nq_, p] -= 0.5; Wr[nq_, q] += 0.5
    ring_results = {}
    for K, active in ((1, [0]), (4, [0, 2, 4, 6]), (8, list(range(L)))):
        rng = np.random.default_rng(20261227 + K)
        vals = np.zeros(L)
        if K == 1:
            vals[active] = 0.25
        else:
            vals[active] = rng.uniform(-0.4, 0.4, K)
        h = np.zeros(28)
        for i in active:
            p, q = pairs[i]
            h[p], h[q] = vals[i], -vals[i]
        err_d = 0.0
        err_sum = 0.0
        max_pre = 0.0
        square_counts = []
        for t in range(0, 17):
            # verify diff values and simultaneous sum squares on all positions
            cur = []
            for i in range(L):
                p, q = pairs[i]
                di = (h[p] - h[q]) / 2
                si = h[p] + h[q]
                exp = vals[(i - t) % L]
                err_d = max(err_d, abs(di - exp))
                # after the first update (t>=1) pair state is (phi(z),phi(-z)) and sum == diff^2
                if t >= 1:
                    err_sum = max(err_sum, abs(si - exp * exp))
                cur.append(exp)
            square_counts.append(sum(1 for v in cur if v != 0.0))
            zpre = h @ Wr.T
            max_pre = max(max_pre, float(np.max(np.abs(zpre))))
            h, _ = activation(zpre)
        ring_results[K] = {
            "max_diff_err": float(err_d), "max_sum_vs_square_err": float(err_sum),
            "max_abs_preactivation": float(max_pre),
            "active_positions": active,
            "nonzero_square_positions_per_step": int(square_counts[1]),
        }
    record("multi_memory_ring_8positions",
           ring_results,
           all(v["max_diff_err"] < 1e-14 and v["max_sum_vs_square_err"] < 1e-14 and v["max_abs_preactivation"] <= 0.4001
               for v in ring_results.values()))

    # 5. lcm combination schedule for two rings of coprime periods
    lcm_results = {}
    for m, n in ((3, 5), (7, 11), (13, 17)):
        T = math.lcm(m, n)
        seq = [(t % m, t % n) for t in range(T)]
        unique = len(set(seq))
        repeat = seq[0] == (0, 0) and all(seq[(t + T) % T] == seq[t] for t in range(T))
        lcm_results[f"{m}x{n}"] = {"T": T, "unique": unique, "all_mn": unique == m * n == T,
                                    "period": repeat, "expected_T": m * n // math.gcd(m, n)}
    record("lcm_combination_schedules", lcm_results,
           all(v["all_mn"] and v["period"] and v["T"] == v["expected_T"] for v in lcm_results.values()))

    # 6. multiplication cross-term identity and frequency mixing
    rng = np.random.default_rng(7)
    xs = rng.uniform(-0.25, 0.25, 5000)
    ys = rng.uniform(-0.25, 0.25, 5000)
    fx, _ = activation(xs + ys)
    fxm, _ = activation(xs)
    fym, _ = activation(ys)
    cross_err = float(np.max(np.abs((fx - fxm - fym) - xs * ys)))
    record("activation_cross_product_identity_err", cross_err, cross_err < 1e-14)
    tgrid = np.arange(4096)
    w1, w2 = 2 * math.pi * 5 / 4096, 2 * math.pi * 13 / 4096
    A = B = 0.1
    xt = A * np.cos(w1 * tgrid)
    yt = B * np.cos(w2 * tgrid)
    prod = xt * yt
    fprod = np.abs(np.fft.rfft(prod))
    peak_spec = []
    diff_bin, sum_bin = 13 - 5, 13 + 5
    peaks = [int(np.argmax(fprod[max(0, diff_bin - 1):diff_bin + 2]) + max(0, diff_bin - 1)),
             int(np.argmax(fprod[sum_bin - 1:sum_bin + 2]) + sum_bin - 1)]
    peak_spec = {"expected_bins": [diff_bin, sum_bin], "detected_bins": peaks,
                 "amp_at_expected": [float(fprod[diff_bin]), float(fprod[sum_bin])],
                 "median_floor": float(np.median(fprod))}
    record("frequency_mixing_peaks", peak_spec, sorted(peaks) == [diff_bin, sum_bin],
           "product of cosines yields difference and sum bins")

    # 7. multiplication from squares: xy = ((x+y)/2)^2 - ((x-y)/2)^2
    xs2 = rng.uniform(-0.4, 0.4, 10000)
    ys2 = rng.uniform(-0.4, 0.4, 10000)
    p = ((xs2 + ys2) / 2) ** 2 - ((xs2 - ys2) / 2) ** 2
    mult_err = float(np.max(np.abs(p - xs2 * ys2)))
    bound = float(max(np.max(np.abs((xs2 + ys2) / 2)), np.max(np.abs((xs2 - ys2) / 2))))
    record("multiplication_from_squares_err", mult_err, mult_err < 1e-15 and bound <= 0.5, f"max_abs_argument={bound}")

    out = {"checks": checks, "all_pass": all(c["pass"] for c in checks)}
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(c['pass'] for c in checks)}/{len(checks)} theory checks passed")
    assert out["all_pass"], "theory check failure"


if __name__ == "__main__":
    main()
