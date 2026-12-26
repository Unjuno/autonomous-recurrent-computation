"""PS01 zero-learning verification: simultaneous propagation and cross-term.

Checks F(h)=phi(W h) with the fixed ARC activation, width>=14:
central-interval identity F(a+b)-F(a)-F(b) = (W a) * (W b) (elementwise),
central finite-difference Jacobian diag(W b) W, and its failure in saturated
regions. No training, no architecture change.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from arc.core import activation  # noqa: E402

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(20261227)


def central_preact_inputs(n, rng, bound=0.22, batch=512):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    za = rng.uniform(-bound, bound, size=(batch, n))
    zb = rng.uniform(-bound, bound, size=(batch, n))
    a = za @ Q  # since Q^T @ za = (za @ Q)^T for row samples? check: row a = Q^T za_col -> a_row = za_row @ Q
    b = zb @ Q
    return Q, a, b, za, zb


def main():
    res = {}
    for n in (14, 28, 56):
        Q, a, b, za, zb = central_preact_inputs(n, rng)
        w = Q
        Fa, _ = activation(a @ w.T)
        Fb, _ = activation(b @ w.T)
        Fab, _ = activation((a + b) @ w.T)
        lhs = Fab - Fa - Fb
        rhs = za * zb
        err = float(np.max(np.abs(lhs - rhs)))
        max_pre = float(max(np.max(np.abs(za)), np.max(np.abs(zb)), np.max(np.abs(za + zb))))
        # finite-difference derivative wrt a of identity difference: (W da) * (W b)
        dirs = rng.normal(size=(16, n))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        eps = 1e-6
        asub, bsub, zbsub = a[:16], b[:16], zb[:16]
        Fap, _ = activation((asub + eps * dirs + bsub) @ w.T)
        Fam, _ = activation((asub - eps * dirs + bsub) @ w.T)
        Fap0, _ = activation((asub + eps * dirs) @ w.T)
        Fam0, _ = activation((asub - eps * dirs) @ w.T)
        fd = ((Fap - Fap0) - (Fam - Fam0)) / (2 * eps)
        analytic = (dirs @ w.T) * zbsub
        jac_err = float(np.max(np.abs(fd - analytic)))
        res[f"central_N{n}"] = {"identity_max_err": err, "max_abs_preactivation": max_pre,
                                  "jacobian_fd_max_err": jac_err, "batch": a.shape[0]}
    # exhaustive 11x11 scalar grid along two coordinates (N=14, W=I)
    xs = np.linspace(-0.4, 0.4, 11)
    gerr = 0.0
    for x in xs:
        for y in xs:
            a = np.zeros((1, 14)); b = np.zeros((1, 14))
            a[0, 0] = x; b[0, 1] = y
            Fa, _ = activation(a)
            Fb, _ = activation(b)
            Fab, _ = activation(a + b)
            gerr = max(gerr, float(np.max(np.abs((Fab - Fa - Fb) - a * b))))
    res["exhaustive_grid_11x11_central"] = {"max_err": gerr, "n_points": 121}
    # saturation region: identity should fail where preactivations leave [-0.5,0.5]
    n = 28
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    za = rng.uniform(-0.9, 0.9, size=(512, n))
    zb = rng.uniform(-0.9, 0.9, size=(512, n))
    a = za @ Q
    b = zb @ Q
    Fa, _ = activation(a @ Q.T)
    Fb, _ = activation(b @ Q.T)
    Fab, _ = activation((a + b) @ Q.T)
    lhs = Fab - Fa - Fb
    rhs = za * zb
    err_sat = float(np.max(np.abs(lhs - rhs)))
    frac_central = float(np.mean((np.abs(za) <= 0.5) & (np.abs(zb) <= 0.5) & (np.abs(za + zb) <= 0.5)))
    res["saturation_region_N28"] = {"identity_max_err": err_sat, "fraction_all_central": frac_central}
    res["verdict"] = {
        "central_identity_holds": all(res[f"central_N{n}"]["identity_max_err"] < 1e-14 for n in (14, 28, 56)),
        "jacobian_fd_holds": all(res[f"central_N{n}"]["jacobian_fd_max_err"] < 1e-7 for n in (14, 28, 56)),
        "exhaustive_grid_holds": gerr < 1e-14,
        "saturation_violates_identity": err_sat > 1e-2,
    }
    res["verdict"]["ps01_pass"] = all(res["verdict"].values())
    (HERE / "PS01_RESULTS.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    assert res["verdict"]["ps01_pass"]


if __name__ == "__main__":
    main()
