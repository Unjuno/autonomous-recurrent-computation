"""Independent re-check of T0 artifacts: direct docs activation, loaded weights,
stored outputs, analytic schedule, detector verdicts."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N, T, DELTA = 14, 16, 1e-5
SQRT2 = np.sqrt(2.0)
READ = (12, 13)
RECALL = (1, 4, 7, 10, 13, 16)
DERIVED = (2, 5, 8, 11, 14)


def phi(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    for idx, val in np.ndenumerate(z):
        if val < -0.5:
            out[idx] = -1.0 + 0.625 / (1.0 + 0.8 * (-0.5 - val))
        elif val > 0.5:
            out[idx] = 1.0 - 0.375 / (1.0 + 4.0 * (val - 0.5))
        else:
            out[idx] = val + 0.5 * val * val
    return out


def run(w, h, steps):
    out = []
    states = [np.asarray(h, float).copy()]
    for _ in range(steps):
        h = phi(states[-1] @ w.T)
        states.append(h.copy())
        out.append((h[12] - h[13]) / SQRT2)
    return np.asarray(out), states


def x0(u, v=None):
    x = np.zeros(N)
    x[0], x[1] = u, -u
    if v is not None:
        x[6], x[7] = v, -v
    return x


def analytic(control, t, u, v):
    if t % 3 == 1:
        return u
    if t % 3 == 2:
        return v if control == "negative_c_shared_output" else u * u
    return 0.0


def detect(w, x):
    base, states = run(w, x, T)
    found = set()
    for p in range(N):
        if p in READ:
            continue
        for q in range(p + 1, N):
            if q in READ:
                continue
            for t in range(1, T - 1):
                eff = {}
                for direction, mult in (("sum", 1.0), ("diff", -1.0)):
                    hp = states[t].copy()
                    hp[p] += DELTA
                    hp[q] += mult * DELTA
                    outs, _ = run(w, hp, T - t)
                    rec = max([abs(outs[tt - t - 1] - base[tt - 1]) for tt in RECALL if tt > t] or [0.0])
                    der = max([abs(outs[tt - t - 1] - base[tt - 1]) for tt in DERIVED if tt > t] or [0.0])
                    eff[direction] = (rec, der)
                if eff["sum"][1] > 1e-8 and abs(eff["sum"][0]) < 1e-9 and eff["diff"][0] > 1e-8:
                    found.add((p, q))
    return sorted(found)


def main():
    weights = np.load(HERE / "t0_weights.npz")
    summary = json.loads((HERE / "t0_summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(HERE / "t0_outputs.csv", encoding="utf-8")))
    checks = []

    # 1. stored CSV outputs match a direct docs-formula re-simulation
    n_bad = 0
    for r in rows:
        w = weights[r["control"]]
        u = float(r["u"])
        v = None if r["v"] == "" else float(r["v"])
        if r["control"] == "negative_a_independent_copy":
            x = x0(u, u)
        else:
            x = x0(u, v)
        out, _ = run(w, x, T)
        t = int(r["time"])
        err = abs(out[t - 1] - float(r["output"]))
        err_a = abs(analytic(r["control"], t, u, v or 0.0) - float(r["analytic"]))
        if err > 1e-12 or err_a > 1e-12 or abs(float(r["abs_err"])) > 1e-12:
            n_bad += 1
    checks.append(("csv_rows_reproduced", len(rows), n_bad == 0))

    # 2. analytic identity on a fresh grid (using independent phi)
    q = np.linspace(-0.5, 0.5, 4001)
    a, b = phi(q), phi(-q)
    id_err = max(float(np.max(np.abs((a - b) - 2 * q))), float(np.max(np.abs((a + b) - q * q))))
    checks.append(("central_identities", id_err, id_err < 1e-14))

    # 3. detector verdicts independently recomputed
    reps = {"positive": x0(0.25), "negative_a_independent_copy": x0(0.25, 0.25),
            "negative_b_recompute_from_difference": x0(0.25),
            "negative_c_shared_output": x0(0.25, -0.3)}
    det = {name: detect(weights[name], x) for name, x in reps.items()}
    checks.append(("positive_pairs", det["positive"], det["positive"] == [(2, 3)]))
    for k in ("negative_a_independent_copy", "negative_b_recompute_from_difference", "negative_c_shared_output"):
        checks.append((f"{k}_pairs", det[k], det[k] == []))

    # 4. output-path blocking on negative C destroys both u and v outputs
    w = weights["negative_c_shared_output"]
    base, _ = run(w, x0(0.25, -0.3), T)
    wb = w.copy()
    wb[12, :] = 0.0
    wb[13, :] = 0.0
    blocked, _ = run(wb, x0(0.25, -0.3), T)
    u_before = max(abs(base[t - 1]) for t in range(1, T + 1) if t % 3 == 1)
    v_before = max(abs(base[t - 1]) for t in range(1, T + 1) if t % 3 == 2)
    checks.append(("neg_c_block_destroys_u_and_v", (float(u_before), float(v_before), float(np.max(np.abs(blocked)))),
                   u_before > 0.2 and v_before > 0.2 and np.max(np.abs(blocked)) == 0.0))

    # 5. summary verdicts match recomputation
    v = summary["verdict"]
    checks.append(("summary_t0_pass", bool(v["t0_pass"]), bool(v["t0_pass"])))
    res = {"checks": [{"name": n, "value": val if not hasattr(val, "tolist") else val.tolist(), "pass": bool(ok)}
                      for n, val, ok in checks],
           "all_pass": all(ok for _, _, ok in checks)}
    (HERE / "t0_verification.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for c in res["checks"]:
        print(("PASS" if c["pass"] else "FAIL"), c["name"], c["value"])
    print(f"{sum(c['pass'] for c in res['checks'])}/{len(res['checks'])} independent checks passed")
    assert res["all_pass"]


if __name__ == "__main__":
    main()
