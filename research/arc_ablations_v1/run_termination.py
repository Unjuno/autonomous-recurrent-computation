"""AB-17 pilot: fixed horizon vs external observer vs learned halt on a hold-output task.

Task: u,v ~ U[-0.4,0.4], fixed input coords0,1; target = 0.5(u+v)^2 at readout times
[5,8,11] (same target held across times), horizon16. ARC width64 phi tied fixed readout.
Derived termination policies are external/extra-head interventions, not Original ARC.
"""
from __future__ import annotations
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from run_ablations import VariantNet, activation_fn

HERE = Path(__file__).resolve().parent


def make_data(seed, device):
    rng = np.random.default_rng(17000 + seed)
    ntr, nva, nte = 2048, 512, 2048
    xyz = rng.uniform(-0.4, 0.4, (ntr + nva + nte, 2)).astype(np.float32)
    out = {}
    for name, sl in (("train", slice(0, ntr)), ("val", slice(ntr, ntr + nva)),
                     ("test", slice(ntr + nva, None))):
        v = xyz[sl]
        x = np.zeros((len(v), 64), dtype=np.float32)
        x[:, :2] = v
        y = (0.5 * (v[:, 0] + v[:, 1]) ** 2).astype(np.float32)
        out[name] = (x, y)
    return out


def run_seed(seed, device, updates=800, batch=128, horizon=16, times=(5, 8, 11)):
    base = make_data(seed, device)
    cfg = {"width": 64, "horizon": horizon, "times": list(times), "activation": "phi",
           "sharing": "tied", "readout": "fixed", "init_seed": 19000 + seed}
    net = VariantNet(cfg, device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    x_tr = torch.from_numpy(base["train"][0]).to(device)
    y_tr = torch.from_numpy(base["train"][1]).to(device)
    var = y_tr.var(unbiased=False).clamp_min(1e-8)
    inv = 1.0 / var
    rng = np.random.default_rng(seed + 3000)
    bidx = rng.integers(0, len(x_tr), size=(updates, batch))
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        out = net(x_tr[idx])[:, :, 0]
        pred = out[:, 4:]  # hold target from t=4 through horizon-1
        loss = ((pred - y_tr[idx, None]) ** 2).mean() * inv
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0

    def scalar_nmse(split, tcols):
        x = torch.from_numpy(base[split][0]).to(device)
        y = torch.from_numpy(base[split][1]).to(device)
        with torch.no_grad():
            o = net(x)[:, :, 0]
            p = o[:, list(tcols)]
            per = ((p - y[:, None]) ** 2).mean(0) * inv
        return per, o

    val_per, _ = scalar_nmse("val", times)
    test_per, _ = scalar_nmse("test", times)
    # validation tolerance selection for external observer
    x_val = torch.from_numpy(base["val"][0]).to(device)
    y_val = torch.from_numpy(base["val"][1]).to(device)
    with torch.no_grad():
        o_val = net(x_val)[:, :, 0]
    def observer_policy(o, y, tol):
        # first t>=4 where |o_t-o_(t-1)|<=tol and |o_(t-1)-o_(t-2)|<=tol, else last horizon
        B = o.shape[0]
        stop = torch.full((B,), horizon - 1, dtype=torch.long, device=o.device)
        done = torch.zeros(B, dtype=torch.bool, device=o.device)
        for t in range(4, horizon):
            cond = ((o[:, t] - o[:, t - 1]).abs() <= tol) & ((o[:, t - 1] - o[:, t - 2]).abs() <= tol)
            cond = cond & (~done)
            stop = torch.where(cond, torch.full_like(stop, t), stop)
            done = done | cond
        idx = stop
        chosen = o.gather(1, idx[:, None])[:, 0]
        return stop, chosen
    best = None
    for tol in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
        st, ch = observer_policy(o_val, y_val, tol)
        mse = float((((ch - y_val) ** 2) * inv).mean())
        if best is None or mse < best[0]:
            best = (mse, tol)
    tol = best[1]
    x_te = torch.from_numpy(base["test"][0]).to(device)
    y_te = torch.from_numpy(base["test"][1]).to(device)
    with torch.no_grad():
        o_te = net(x_te)[:, :, 0]
    stop_ext, chosen_ext = observer_policy(o_te, y_te, tol)
    fixed_last = o_te[:, horizon - 1]
    errs = ((o_te - y_te[:, None]) ** 2) * inv
    # learned halt head: logistic from state h_t at t>=4; supervised oracle stop first t>=4 err<=0.05 else horizon-1
    # collect states on train
    with torch.no_grad():
        x_tr_dev = x_tr
        h = x_tr_dev
        states = []
        for t in range(horizon):
            h = net.act(h @ net.Ws[0].T)
            states.append(h)
        states = torch.stack(states, dim=1)  # B,H,N
        o_tr_all = torch.stack([(states[:, t, 12] - states[:, t, 13]) / math.sqrt(2.0)
                                for t in range(horizon)], dim=1)
    err_tr = ((o_tr_all[:, 4:] - y_tr[:, None]) ** 2) * inv
    stop_lab = torch.full((len(x_tr),), horizon - 1, dtype=torch.long, device=device)
    for t in range(horizon - 2, 3, -1):
        ok = o_tr_all[:, t]  # placeholder
    # vectorized first qualifying time
    qual = (err_tr <= (0.05 ** 2) / inv)  # normalized err <= (0.05/std)^2; use direct abs threshold below
    abs_err_tr = (o_tr_all[:, 4:] - y_tr[:, None]).abs()
    qual = abs_err_tr <= 0.05
    anyq = qual.any(dim=1)
    firstq = qual.float().argmax(dim=1) + 4
    stop_lab = torch.where(anyq, firstq, torch.tensor(horizon - 1, device=device))
    # logistic gate logits = states[:,4:] @ a + b; target stop at first qualified t (all t>=label positive? train as per-time indicator t>=oracle? stop decision boundary)
    gate = nn.Linear(64, 1).to(device)
    states_flat = states[:, 4:, :].reshape(-1, 64)
    labels = torch.zeros(horizon - 4, len(x_tr), device=device)
    for t in range(4, horizon):
        labels[t - 4] = (t >= stop_lab).float()
    optg = torch.optim.Adam(gate.parameters(), lr=1e-2)
    yb = labels.T.reshape(-1)
    for _ in range(200):
        logits = gate(states_flat)[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
        optg.zero_grad(); loss.backward(); optg.step()
    with torch.no_grad():
        st_h = states[:, 4:, :]
        probs = torch.sigmoid(gate(st_h.reshape(-1, 64)).reshape(len(x_tr), horizon - 4, 1)[..., 0])
        o_tr_sub = o_tr_all[:, 4:]
        # collect test states
        h = x_te
        tstates = []
        for t in range(horizon):
            h = net.act(h @ net.Ws[0].T)
            tstates.append(h)
        tstates = torch.stack(tstates, dim=1)
        probs_te = torch.sigmoid(gate(tstates[:, 4:, :].reshape(-1, 64)).reshape(len(x_te), horizon - 4, 1)[..., 0])
        stop_l = torch.full((len(x_te),), horizon - 1, dtype=torch.long, device=device)
        for j in range(horizon - 4):
            cond = (probs_te[:, j] > 0.5)
            unused = stop_l == horizon - 1
            # only assign if not already; need own mask
            if j == 0:
                done = torch.zeros(len(x_te), dtype=torch.bool, device=device)
            assign = cond & (~done) & (stop_l == horizon - 1)
            stop_l = torch.where(assign, torch.full_like(stop_l, 4 + j), stop_l)
            done = done | assign
        chosen_l = o_te.gather(1, stop_l[:, None])[:, 0]
    def rmse(a):
        return float(torch.sqrt((((a - y_te) ** 2) * inv).mean()))
    return {
        "seed": seed, "wall_seconds": wall,
        "final_fixed_test_rmse_norm": rmse(o_te[:, horizon - 1]),
        "fixed_readout_times_test_nmse": [float(v) for v in test_per],
        "observer_tol": tol, "observer_test_rmse_norm": rmse(chosen_ext),
        "observer_mean_stop_time": float(stop_ext.float().mean()),
        "observer_stop_frac_early": float((stop_ext < horizon - 1).float().mean()),
        "observer_false_stop_frac": float(((stop_ext < horizon - 1) & ((chosen_ext - y_te).abs() > 0.05)).float().mean()),
        "learned_halt_test_rmse_norm": rmse(chosen_l),
        "learned_halt_mean_stop_time": float(stop_l.float().mean()),
        "learned_halt_stop_frac_early": float((stop_l < horizon - 1).float().mean()),
        "learned_halt_false_stop_frac": float(((stop_l < horizon - 1) & ((chosen_l - y_te).abs() > 0.05)).float().mean()),
        "params_arc": int(sum(p.numel() for p in net.parameters())),
        "params_halt_head": int(sum(p.numel() for p in gate.parameters())),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = [run_seed(s, device) for s in range(5)]
    (HERE / "termination_ab17_runs.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
