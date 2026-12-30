"""SC-AB01/03/06/09 pilot: fixed-W/B sequential ARC on the shared 5-seed regression task.

Derived sequential interface (NOT Original ARC one-shot semantics; frozen
arc/core.py untouched): h_t = phi(W h_{t-1} + B x_t) [preact] or
phi(W (h_{t-1} + B x_t)) [prestate], with fixed W shared for ingestion and
autonomous compute, fixed phi, fixed differential readout, and fixed B=e0
(primary) or learned B (init e0). Tokens u,v,w arrive one per step for steps
0,1,2; steps3..15 are autonomous. Readouts at [7,11,15] match packed one-shot
baseline tokens/targets/horizon. All comparisons use paired seeds0..4, same
data split and optimizer. Original ARC preserved; variants are derived.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_prefix128_v1"))
from arc_core_torch_fast import _PhiFn  # noqa: E402

torch.set_num_threads(1)
SQRT2 = math.sqrt(2.0)
WIDTH = 64
HORIZON = 16
TIMES = [7, 11, 15]
PREP_TOKENS = 3


def fast_phi(z):
    return _PhiFn.apply(z)


def make_data(seed, device):
    rng = np.random.default_rng(7000 + seed)
    ntr, nva, nte = 2048, 512, 2048
    xyz = rng.uniform(-0.4, 0.4, (ntr + nva + nte, 3)).astype(np.float32)
    splits = {"train": xyz[:ntr], "val": xyz[ntr:ntr + nva], "test": xyz[ntr + nva:]}
    out = {}
    for name, v in splits.items():
        u, v2, w = v[:, 0], v[:, 1], v[:, 2]
        y = np.stack([0.5 * (u + v2) ** 2, u * v2, u * u + v2 * v2], axis=1).astype(np.float32)
        out[name] = (v, y)
    return out


class PackedARC(nn.Module):
    def __init__(self, width, horizon, init_seed, device):
        super().__init__()
        self.N = width
        self.horizon = horizon
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        W = torch.randn(width, width, generator=g) / math.sqrt(width)
        self.W = nn.Parameter(W)
        self.to(device)

    def forward(self, tokens):
        x = torch.zeros(len(tokens), self.N, device=tokens.device)
        x[:, :3] = tokens
        h = x
        outs = []
        for _ in range(self.horizon):
            h = fast_phi(h @ self.W.T)
            outs.append((h[:, 12] - h[:, 13]) / SQRT2)
        return torch.stack(outs, dim=1)


class SeqARC(nn.Module):
    def __init__(self, width, horizon, fixed_B, prestate, reset_tokens, init_seed, device):
        super().__init__()
        self.N = width
        self.horizon = horizon
        self.prestate = bool(prestate)
        self.reset_tokens = bool(reset_tokens)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(init_seed))
        W = torch.randn(width, width, generator=g) / math.sqrt(width)
        self.W = nn.Parameter(W)
        B0 = torch.zeros(width, 1)
        B0[0, 0] = 1.0
        if fixed_B:
            self.register_buffer("B", B0)
        else:
            self.B = nn.Parameter(B0)
        self.to(device)

    def step(self, h, token, t):
        if token is not None:
            if self.reset_tokens:
                h = torch.zeros_like(h)
            x = token.view(-1, 1)
            bx = x @ self.B.T
            if self.prestate:
                z = (h + bx) @ self.W.T
            else:
                z = h @ self.W.T + bx
        else:
            z = h @ self.W.T
        h2 = fast_phi(z)
        out = (h2[:, 12] - h2[:, 13]) / SQRT2
        return h2, out

    def forward_all(self, tokens):
        B = len(tokens)
        h = torch.zeros(B, self.N, device=tokens.device)
        outs = []
        for t in range(self.horizon):
            tok = tokens[:, t] if t < PREP_TOKENS else None
            h, o = self.step(h, tok, t)
            outs.append(o)
        return torch.stack(outs, dim=1)

    def prefix_state(self, tokens):
        B = len(tokens)
        h = torch.zeros(B, self.N, device=tokens.device)
        for t in range(PREP_TOKENS):
            h, _ = self.step(h, tokens[:, t], t)
        return h

    def suffix_from_state(self, h, times):
        outs = {}
        for t in range(PREP_TOKENS, self.horizon):
            h, o = self.step(h, None, t)
            if t in times:
                outs[t] = o
        return torch.stack([outs[t] for t in times], dim=1)


def eval_model(model, base, invvar, split, times, device, is_packed):
    u, y = base[split]
    tokens = torch.from_numpy(u).to(device)
    yt = torch.from_numpy(y).to(device)
    with torch.no_grad():
        if is_packed:
            pred = model(tokens)[:, times]
        else:
            pred = model.forward_all(tokens)[:, times]
        nmse = ((pred - yt) ** 2).mean(0) * invvar
    return [float(v) for v in nmse], pred


def causal_eval(model, base, invvar, times, device, seed):
    u_te, y_te_np = base["test"]
    tokens = torch.from_numpy(u_te).to(device)
    yt = torch.from_numpy(y_te_np).to(device)

    def nmse_and_pred_from_state(hstate):
        with torch.no_grad():
            pred = model.suffix_from_state(hstate, times)
            nmse = ((pred - yt) ** 2).mean(0) * invvar
        return float(nmse.max()), pred

    with torch.no_grad():
        base_pred = model.forward_all(tokens)[:, times]
        base_nmse = float((((base_pred - yt) ** 2).mean(0) * invvar).max())
        h3 = model.prefix_state(tokens)
        state_norm = float(h3.norm(dim=1).mean())
        rng = np.random.default_rng(seed + 9090)
        perm = torch.from_numpy(rng.permutation(len(tokens))).to(device)
        h_shuf = h3[perm]
        rand = torch.from_numpy(rng.standard_normal(h3.shape).astype(np.float32)).to(device)
        norms = h3.norm(dim=1, keepdim=True).clamp_min(1e-8)
        h_rand = rand / rand.norm(dim=1, keepdim=True).clamp_min(1e-8) * norms
        eps = 0.1 * norms.mean().item()
        W = model.W.detach()
        Vh = torch.linalg.svd(W, full_matrices=False)[2]
        v_top = Vh[0].to(device)
        h_top = h3 + eps * v_top[None, :]
        v_rand = torch.from_numpy(rng.standard_normal(model.N).astype(np.float32)).to(device)
        v_rand = v_rand / v_rand.norm().clamp_min(1e-8)
        h_dir = h3 + eps * v_rand[None, :]
        reset_u = model.reset_tokens
        model.reset_tokens = False
        tokens_uv0 = tokens.clone()
        tokens_uv0[:, 0] = 0.0
        tokens_uv0[:, 1] = 0.0
        pred_uv0 = model.forward_all(tokens_uv0)[:, times]
        model.reset_tokens = reset_u
    rows = []
    interventions = [("baseline", base_nmse, base_pred)]
    for name in ("zero_carried_state", "shuffled_carried_state",
                 "norm_matched_random_state", "perturb_top_singular_direction_eps0.1norm",
                 "perturb_random_direction_eps0.1norm"):
        aw = {
            "zero_carried_state": torch.zeros_like(h3),
            "shuffled_carried_state": h_shuf,
            "norm_matched_random_state": h_rand,
            "perturb_top_singular_direction_eps0.1norm": h_top,
            "perturb_random_direction_eps0.1norm": h_dir,
        }[name]
        nmse, pred = nmse_and_pred_from_state(aw)
        interventions.append((name, nmse, pred))
    with torch.no_grad():
        nmse_uv0 = float((((pred_uv0 - yt) ** 2).mean(0) * invvar).max())
    interventions.append(("earlier_tokens_zeroed_uv", nmse_uv0, pred_uv0))
    for name, nmse, pred in interventions:
        diff = float((pred - base_pred).abs().mean().item()) if pred is not None else 0.0
        maxdiff = float((pred - base_pred).abs().max().item()) if pred is not None else 0.0
        rows.append({
            "variant": "seq_fixed_preact_full", "seed": seed, "intervention": name,
            "test_max_nmse": nmse, "delta_nmse_vs_base": nmse - base_nmse,
            "pred_mean_abs_diff": diff, "pred_max_abs_diff": maxdiff,
            "prefix_state_mean_l2_norm": state_norm,
        })
    return rows


def train_config(name, cfg, seed, updates, batch, device, do_causal=False):
    base = make_data(seed, device)
    u_tr, y_tr_np = base["train"]
    tokens_tr = torch.from_numpy(u_tr).to(device)
    y_tr = torch.from_numpy(y_tr_np).to(device)
    var = y_tr.var(dim=0, unbiased=False)
    invvar = 1.0 / torch.where(var > 0, var, torch.ones_like(var))
    width = cfg["width"]
    horizon = cfg["horizon"]
    times = cfg["times"]
    is_packed = cfg["input_mode"] == "packed"
    if is_packed:
        model = PackedARC(width, horizon, 9000 + seed, device)
    else:
        model = SeqARC(width, horizon, cfg["fixed_B"], cfg["prestate"],
                       cfg["reset_tokens"], 9000 + seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 2000)
    bidx = rng.integers(0, len(u_tr), size=(updates, batch))
    tbptt = int(cfg.get("tbptt", 0))
    loss_mode = cfg.get("loss_mode", "intermediate")
    t0 = time.perf_counter()
    for step in range(updates):
        idx = bidx[step]
        tokens = tokens_tr[idx]
        yb = y_tr[idx]
        opt.zero_grad()
        if is_packed:
            out = model(tokens)
            pred = out[:, times]
            if loss_mode == "terminal":
                loss = (((pred[:, 2] - yb[:, 2]) ** 2) * invvar[2]).mean()
            else:
                loss = (((pred - yb) ** 2) * invvar).mean()
            loss.backward()
        elif tbptt <= 0:
            out = model.forward_all(tokens)
            pred = out[:, times]
            if loss_mode == "terminal":
                loss = (((pred[:, 2] - yb[:, 2]) ** 2) * invvar[2]).mean()
            else:
                loss = (((pred - yb) ** 2) * invvar).mean()
            loss.backward()
        else:
            h = torch.zeros(batch, model.N, device=device)
            target_map = {t: j for j, t in enumerate(times)}
            for cs in range(0, horizon, tbptt):
                ce = min(horizon, cs + tbptt)
                if cs > 0:
                    h = h.detach()
                chunk_outputs = {}
                for t in range(cs, ce):
                    tok = tokens[:, t] if t < PREP_TOKENS else None
                    h, o = model.step(h, tok, t)
                    if t in target_map:
                        chunk_outputs[t] = o
                terms = []
                for t, o in chunk_outputs.items():
                    j = target_map[t]
                    if loss_mode == "terminal" and j != 2:
                        continue
                    denom = float(batch * (1 if loss_mode == "terminal" else len(times)))
                    terms.append((((o - yb[:, j]) ** 2) * invvar[j]).sum() / denom)
                if terms:
                    loss_c = sum(terms)
                    loss_c.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        frac = step / max(1, updates - 1)
        lr = 3e-4 + (3e-3 - 3e-4) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.step()
    wall = time.perf_counter() - t0
    vn, _ = eval_model(model, base, invvar, "val", times, device, is_packed)
    tn, _ = eval_model(model, base, invvar, "test", times, device, is_packed)
    replay_diff = None
    if not is_packed:
        with torch.no_grad():
            tokens_te = torch.from_numpy(base["test"][0]).to(device)
            full = model.forward_all(tokens_te)[:, times]
            h3 = model.prefix_state(tokens_te)
            cont = model.suffix_from_state(h3, times)
            replay_diff = float((full - cont).abs().max().item())
    params = int(sum(p.numel() for p in model.parameters()))
    # Fixed B buffer not in parameters; count projection MACs on 3 ingestion steps.
    if is_packed:
        mac = int(horizon * width * width)
    else:
        mac = int(horizon * width * width + PREP_TOKENS * width)
    row = {
        "variant": name, "seed": seed, "input_mode": cfg["input_mode"],
        "width": width, "horizon": horizon, "times": json.dumps(times),
        "fixed_B": cfg.get("fixed_B", None), "prestate": cfg.get("prestate", None),
        "reset_tokens": cfg.get("reset_tokens", False),
        "loss_mode": cfg.get("loss_mode", "intermediate"), "tbptt": tbptt,
        "updates": updates, "batch": batch, "params": params,
        "mac_per_example": mac,
        "val_max_nmse": max(vn), "test_max_nmse": max(tn),
        "val_nmse_per_target": json.dumps(vn),
        "test_nmse_per_target": json.dumps(tn),
        "pass_val_001": bool(max(vn) <= 0.01),
        "pass_test_001": bool(max(tn) <= 0.01),
        "replay_vs_carry_max_abs_diff": replay_diff,
        "wall_seconds": wall, "device": str(device),
    }
    causals = causal_eval(model, base, invvar, times, device, seed) if do_causal else []
    return row, causals


def configs():
    base = {"width": WIDTH, "horizon": HORIZON, "times": TIMES,
            "input_mode": "seq", "fixed_B": True, "prestate": False,
            "reset_tokens": False, "loss_mode": "intermediate", "tbptt": 0}
    C = {}
    C["packed_oneshot"] = {**base, "input_mode": "packed"}
    C["seq_fixed_preact_full"] = dict(base)
    C["seq_fixed_prestate_full"] = {**base, "prestate": True}
    C["seq_learned_preact_full"] = {**base, "fixed_B": False}
    C["seq_learned_prestate_full"] = {**base, "prestate": True, "fixed_B": False}
    C["seq_learned_preact_w63"] = {**base, "fixed_B": False, "width": 63}
    C["seq_fixed_preact_tbptt8"] = {**base, "tbptt": 8}
    C["seq_fixed_preact_tbptt4"] = {**base, "tbptt": 4}
    C["seq_fixed_preact_tbptt2"] = {**base, "tbptt": 2}
    C["seq_fixed_preact_reset_tokens"] = {**base, "reset_tokens": True}
    C["seq_fixed_preact_terminal_loss"] = {**base, "loss_mode": "terminal"}
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="all")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    C = configs()
    names = list(C) if args.variants == "all" else args.variants.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    rows = []
    causal_rows = []
    for name in names:
        for seed in seeds:
            row, crows = train_config(name, C[name], seed, args.updates, args.batch, device,
                                      do_causal=(name == "seq_fixed_preact_full"))
            rows.append(row)
            causal_rows.extend(crows)
            print(f"{name} s{seed}: val={row['val_max_nmse']:.5g} test={row['test_max_nmse']:.5g} "
                  f"pass={row['pass_test_001']} replay_diff={row['replay_vs_carry_max_abs_diff']} "
                  f"params={row['params']} mac={row['mac_per_example']} wall={row['wall_seconds']:.1f}s",
                  flush=True)
    with (HERE / f"sc_pilot_{args.tag}_runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)
    if causal_rows:
        (HERE / f"sc_ab09_causal_{args.tag}_runs.json").write_text(
            json.dumps(causal_rows, indent=2) + "\n", encoding="utf-8")
    summary = {}
    for name in names:
        rs = [r for r in rows if r["variant"] == name]
        if not rs:
            continue
        summary[name] = {
            "n": len(rs), "params": rs[0]["params"], "mac_per_example": rs[0]["mac_per_example"],
            "val_max_nmse_mean": float(np.mean([r["val_max_nmse"] for r in rs])),
            "val_max_nmse_std": float(np.std([r["val_max_nmse"] for r in rs], ddof=1)),
            "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rs])),
            "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rs], ddof=1)),
            "pass_val_001": sum(bool(r["pass_val_001"]) for r in rs),
            "pass_test_001": sum(bool(r["pass_test_001"]) for r in rs),
            "replay_vs_carry_max_abs_diff_max": max(
                ([float(r["replay_vs_carry_max_abs_diff"]) for r in rs
                  if r["replay_vs_carry_max_abs_diff"] is not None] or [0.0])),
        }
    out = {"study": "sc_sequential_arc_v1_pilot", "tag": args.tag, "seeds": seeds,
           "updates": args.updates, "batch": args.batch, "summary": summary}
    (HERE / f"sc_pilot_{args.tag}_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    if causal_rows:
        csum = {}
        for it in sorted(set(r["intervention"] for r in causal_rows)):
            rr = [r for r in causal_rows if r["intervention"] == it]
            csum[it] = {
                "n": len(rr),
                "test_max_nmse_mean": float(np.mean([r["test_max_nmse"] for r in rr])),
                "test_max_nmse_std": float(np.std([r["test_max_nmse"] for r in rr], ddof=1)),
                "delta_nmse_vs_base_mean": float(np.mean([r["delta_nmse_vs_base"] for r in rr])),
                "pred_mean_abs_diff_mean": float(np.mean([r["pred_mean_abs_diff"] for r in rr])),
            }
        (HERE / f"sc_ab09_causal_{args.tag}_summary.json").write_text(
            json.dumps({"study": "sc_sequential_arc_v1_ab09", "tag": args.tag,
                        "seeds": seeds, "summary": csum}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
