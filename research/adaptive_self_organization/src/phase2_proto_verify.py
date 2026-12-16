"""Pre-run verification of prototype-tied A2 wrapper for Phase 2 pilot v1.

Zero new task-learning updates.  Inputs are deterministic synthetic tensors and
frozen kernel/dense engine behavior; this verifies mathematical equivalence of
prototype expansion/reduction, gradients, permutation symmetry, zero-origin and
input validation before any new learning run is authorized.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src import model as dense_model  # noqa: E402
from src import model_kernel_v1 as kernel  # noqa: E402
from src import model_prototype_v1 as proto  # noqa: E402


def exact_equal(a, b, tol=0.0):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    return diff, bool(diff <= tol)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "experiments" / "phase_02_fusion_v1" / "proto_verification.json"))
    args = parser.parse_args()

    rng = np.random.default_rng(2026122399)
    width = 14
    steps = 3
    batch = 5
    times = np.array([0, 2], dtype=np.int64)
    x = rng.normal(0.0, 0.4, (batch, width))
    y = rng.normal(0.0, 0.4, (batch, len(times)))
    invvar = np.array([1.3, 0.7], dtype=np.float64)
    w = rng.normal(0.0, 0.25, (width, width))
    checks = []

    def add(name, pass_flag, detail):
        checks.append({"name": name, "pass": bool(pass_flag), "detail": detail})

    # 1. Identity assignment equals frozen kernel exactly.
    c = rng.normal(0.0, 0.1, (width, 8))
    assign_id = np.arange(width, dtype=np.int64)
    pred_p = proto.forward(x, w, c, assign_id, steps)
    pred_k = kernel.forward(x, w, c, steps, "A2")
    d_fwd, ok_fwd = exact_equal(pred_p, pred_k, 0.0)
    loss_p, gw_p, gp_p = proto.loss_grad(x, y, w, c, assign_id, steps, times, invvar)
    loss_k, gw_k, gc_k = kernel.loss_grad(x, y, w, c, steps, times, invvar, "A2")
    dl, okl = exact_equal(loss_p, loss_k, 0.0)
    dgw, okgw = exact_equal(gw_p, gw_k, 0.0)
    dgp, okgp = exact_equal(gp_p, gc_k, 0.0)
    add("identity_equals_frozen_kernel", ok_fwd and okl and okgw and okgp,
        {"forward_diff": d_fwd, "loss_diff": dl, "grad_w_diff": dgw, "grad_proto_diff": dgp})

    # 2. Tied assignment equals dense model with expanded coefficients.
    k_proto = 4
    assign = np.array([i % k_proto for i in range(width)], dtype=np.int64)
    rng.shuffle(assign)
    c_proto = rng.normal(0.0, 0.12, (k_proto, 8))
    c_exp = c_proto[assign]
    pred_t = proto.forward(x, w, c_proto, assign, steps)
    pred_d = dense_model.forward(x, w, c_exp, steps, "A2")
    pred_k2 = kernel.forward(x, w, c_exp, steps, "A2")
    dt_k, ok1 = exact_equal(pred_t, pred_k2, 1e-12)
    dt_d, ok2 = exact_equal(pred_t, pred_d, 1e-12)
    loss_t, gw_t, gp_t = proto.loss_grad(x, y, w, c_proto, assign, steps, times, invvar)
    loss_d, gw_d, gc_d = dense_model.loss_grad(x, y, w, c_exp, steps, times, invvar, "A2")
    exp_gp = np.zeros_like(c_proto)
    for j in range(k_proto):
        exp_gp[j] = gc_d[assign == j].sum(axis=0)
    dl2, okl2 = exact_equal(loss_t, loss_d, 1e-12)
    dg2, okg2 = exact_equal(gw_t, gw_d, 1e-12)
    dgp2, okgp2 = exact_equal(gp_t, exp_gp, 1e-12)
    add("tied_equals_dense_expanded", ok1 and ok2 and okl2 and okg2 and okgp2,
        {"vs_kernel_forward": dt_k, "vs_dense_forward": dt_d, "loss": dl2,
         "grad_w": dg2, "grad_proto_vs_sum_grad_c": dgp2})

    # 3. Central finite-difference gradient check on selected W and proto entries.
    eps = 1e-6
    fd_w_max = 0.0
    fd_c_max = 0.0
    for (i, j) in [(0, 0), (3, 7), (width - 1, 2)]:
        wp = w.copy(); wp[i, j] += eps
        wm = w.copy(); wm[i, j] -= eps
        lp = proto.loss_grad(x, y, wp, c_proto, assign, steps, times, invvar)[0]
        lm = proto.loss_grad(x, y, wm, c_proto, assign, steps, times, invvar)[0]
        fd = (lp - lm) / (2 * eps)
        fd_w_max = max(fd_w_max, abs(fd - gw_t[i, j]))
    for (i, j) in [(0, 0), (2, 5), (k_proto - 1, 7)]:
        cp = c_proto.copy(); cp[i, j] += eps
        cm = c_proto.copy(); cm[i, j] -= eps
        lp = proto.loss_grad(x, y, w, cp, assign, steps, times, invvar)[0]
        lm = proto.loss_grad(x, y, w, cm, assign, steps, times, invvar)[0]
        fd = (lp - lm) / (2 * eps)
        fd_c_max = max(fd_c_max, abs(fd - gp_t[i, j]))
    add("finite_difference_gradients", fd_w_max < 1e-6 and fd_c_max < 1e-6,
        {"max_abs_err_w": fd_w_max, "max_abs_err_proto": fd_c_max, "eps": eps})

    # 4. Prototype permutation invariance.
    perm = rng.permutation(k_proto)
    inv_perm = np.argsort(perm)
    c_perm = c_proto[perm]
    assign_perm = inv_perm[assign]
    loss_pm, gw_pm, gp_pm = proto.loss_grad(x, y, w, c_perm, assign_perm, steps, times, invvar)
    d_perm_loss, okpl = exact_equal(loss_pm, loss_t, 1e-12)
    d_perm_gw, okpg = exact_equal(gw_pm, gw_t, 1e-12)
    d_perm_gp, okpc = exact_equal(gp_pm[inv_perm], gp_t, 1e-12)
    add("prototype_permutation_equivariance", okpl and okpg and okpc,
        {"loss": d_perm_loss, "grad_w": d_perm_gw, "grad_proto_after_inverse_perm": d_perm_gp})

    # 5. Zero-origin and shape validation.  The mathematical anchored correction
    # vanishes at zero; FP64 interval-coefficient arithmetic can leave ~1e-19
    # roundoff, so use a predeclared 1e-15 scale check (v1 attempt erroneously
    # required exact 0.0 and is preserved separately as proto_verification_v1_fail.json).
    x0 = np.zeros((2, width), dtype=np.float64)
    pred0 = proto.forward(x0, w, c_proto, assign, steps)
    zero_max = float(np.max(np.abs(pred0)))
    zero_ok = bool(zero_max <= 1e-15)
    bad_cases = 0
    for bad_assign, bad_proto in [
        (np.arange(width - 1), c_proto),
        (np.full(width, k_proto), c_proto),
        (assign, c_proto[:, :7]),
        (assign.astype(float), c_proto),
    ]:
        try:
            proto.forward(x, w, bad_proto, bad_assign, steps)
        except ValueError:
            bad_cases += 1
    add("zero_origin_and_validation", zero_ok and bad_cases == 4,
        {"zero_output_max": zero_max, "zero_tolerance": 1e-15,
         "rejected_bad_cases": bad_cases})

    report = {
        "version": "phase2_fusion_v1_proto_verification",
        "new_learning_updates": 0,
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks),
        "tolerance_note": "identity exact 0; dense-equivalence 1e-12; FD abs error <1e-6",
        "checks": checks,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"pass": report["pass"], "checks_passed": report["checks_passed"],
                      "checks_total": report["checks_total"]}))
    raise SystemExit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
