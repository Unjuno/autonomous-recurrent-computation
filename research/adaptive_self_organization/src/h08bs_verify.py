"""Independent verifier for h08_rl_basis_selection_v6 (evaluation replay + diagnostics, parallel)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs,
    forward as kernel_forward, loss_grad as kernel_loss_grad,
)
OUT = ROOT / "experiments" / "h08_rl_basis_selection_v6"
CFG = ROOT / "configs" / "h08_rl_basis_selection_v6.json"
MAN = OUT / "h08bs_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_selection_v6"))
DATASET_PATH = ARCH / "data" / "h08bs_dataset.npz"
CANDIDATES = ("taskP1", "taskP2", "taskD1", "taskD2")
EVAL_TASKS = ("taskP1", "taskP2", "taskH")
ALL_TASKS = ("taskP1", "taskP2", "taskD1", "taskD2", "taskH")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
HIDDEN = list(range(12))


class PolicyNet(nn.Module):
    def __init__(self, state_dim=10, hidden=32, n_actions=4):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def logits(self, s):
        return self.actor(self.shared(s))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width, task_id):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    x[:, 2 + task_id] = 0.5
    return x


def task_channel(task):
    return ALL_TASKS.index(task)


def initial_w(width, seed):
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr, clip=1.0):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
    sc = min(1.0, clip / max(norm, 1e-12))
    t = opt["step"] + 1
    g_w, g_c = gw * sc, gc * sc
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    nw = w - lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c
    v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    nc = c - lr * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
    opt.update(m_w=m_w, v_w=v_w, m_c=m_c, v_c=v_c, step=t)
    return nw, nc


def nmse_outputs(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def forward_intervene(x, w, c, neuron_ablate=None):
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(x.shape[1], c.shape[0])
    out = np.empty((len(x), 6), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(6):
        z = h @ w.T
        _finite_computation(z, "preactivation")
        h = _phi0_value(z)
        poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
        h = h + poly
        if neuron_ablate is not None:
            h[:, neuron_ablate] = 0.0
        out[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    return out


def entropy_eff(pos):
    s = float(pos.sum())
    if s <= 0:
        return 0.0, 0.0
    q = pos / s
    nz = q[q > 0]
    return float(np.exp(-np.sum(nz * np.log(nz)))), float(q.max())


def build_arrays():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {"raw_train": data["raw_train"], "raw_probe": data["raw_probe"], "raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for task_name in ALL_TASKS:
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
        tid = task_channel(task_name)
        arrays[f"x_train_{task_name}"] = embed(data["raw_train"], width, tid)
        arrays[f"x_validation_{task_name}"] = embed(data["raw_validation"], width, tid)
        arrays[f"x_test_{task_name}"] = embed(data["raw_test"], width, tid)
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in ALL_TASKS}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in ALL_TASKS}
    arrays["x_probe"] = {t: embed(data["raw_probe"], width, task_channel(t)) for t in ALL_TASKS}
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in ALL_TASKS}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ALL_TASKS}
    return arrays


def probe_losses(w, c, x_probe, y_probe, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    out = []
    for task in ALL_TASKS:
        pred = kernel_forward(x_probe[task], w, c, horizon, "A2")
        out.append(float(np.mean(nmse_outputs(pred, y_probe[task], inv[task], active))))
    return out


def state_vec(q, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q[i]) for i in range(5)] + [block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def validation_H_pass(w, c, arrays, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    pred = kernel_forward(arrays["x_validation_taskH"], w, c, horizon, "A2")
    nm = nmse_outputs(pred, arrays["y_taskH_validation"], inv["taskH"], active)
    return bool(np.all(nm <= gate))


def fixed_pretrain_actions(arm, blocks):
    if arm == "NO_PRETRAIN_JOINT":
        return []
    if arm == "FIXED_ALTERNATE_USEFUL":
        return [0 if b % 2 == 0 else 1 for b in range(blocks)]
    if arm == "FIXED_ROUNDROBIN_ALL":
        return [b % 4 for b in range(blocks)]
    return None


def final_metrics(w, c, arrays, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    inv = arrays["inv"]
    out = {}
    for task in ALL_TASKS:
        for split in ("validation", "test"):
            x = arrays[f"x_{split}_{task}"]
            y = arrays[f"y_{task}_{split}"]
            vv = [float(v) for v in nmse_outputs(kernel_forward(x, w, c, horizon, "A2"), y, inv[task], active)]
            tag = "val" if split == "validation" else "test"
            out[f"{task}_{tag}_nmse"] = vv
            out[f"{task}_{tag}_mean"] = float(np.mean(vv))
            out[f"{task}_{tag}_pass"] = bool(np.all(np.array(vv) <= gate))
    out["combined_test_mean"] = sum(out[f"{t}_test_mean"] for t in EVAL_TASKS) / 3.0
    out["task_test_pass_count"] = sum(int(out[f"{t}_test_pass"]) for t in EVAL_TASKS)
    out["preexisting_test_pass_count"] = int(out["taskP1_test_pass"]) + int(out["taskP2_test_pass"])
    return out


def diagnostics(w, c, arrays, inv, cfg):
    active = tuple(int(v) for v in cfg["active_times"])
    profs, tops, effs = [], [], []
    for task in EVAL_TASKS:
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = nmse_outputs(forward_intervene(x_val, w, c), y_val, inv[task], active)
        I = np.empty((12, 3))
        for idx, j in enumerate(HIDDEN):
            I[idx] = nmse_outputs(forward_intervene(x_val, w, c, neuron_ablate=j), y_val, inv[task], active) - base
        mean_imp = I.mean(axis=1)
        pos = np.maximum(mean_imp, 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(12)
        eff, _ = entropy_eff(pos)
        top = set(int(j) for j in np.argsort(-prof)[:4])
        profs.append(prof)
        tops.append(top)
        effs.append(float(eff))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    sv = np.linalg.svd(w, compute_uv=False)
    p = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    return {
        "profile_overlap_H_vs_P12": 0.5 * (float(np.sum(np.minimum(profs[2], profs[0]))) + float(np.sum(np.minimum(profs[2], profs[1])))),
        "top4_jaccard_H_vs_P12": 0.5 * (jaccard(tops[2], tops[0]) + jaccard(tops[2], tops[1])),
        "profile_overlap_P1_vs_P2": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_P1_vs_P2": jaccard(tops[0], tops[1]),
        "effective_neurons_P1": effs[0], "effective_neurons_P2": effs[1], "effective_neurons_H": effs[2],
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    arrays = build_arrays()
    inv = arrays["inv"]
    arm, seed = rec["arm"], int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["model_checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["model_checkpoint_sha256"]:
        return {"rid": rid, "bad": [["model_hash"]], "maxd": maxd}
    policy = None
    if arm in RL_ARMS:
        pp = ARCH / rec["policy_checkpoint"]
        if not pp.is_file() or raw_hash(pp) != rec["policy_checkpoint_sha256"]:
            return {"rid": rid, "bad": [["policy_hash"]], "maxd": maxd}
        policy = PolicyNet(10, int(cfg["policy_hidden"]), 4)
        policy.load_state_dict(torch.load(pp, map_location="cpu"))
        policy.eval()
        if len(rec.get("episode_returns") or []) != int(cfg["episodes"]):
            bad.append(["episode_returns_len"])
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    p_blocks, p_upb = int(cfg["pretrain_blocks"]), int(cfg["updates_per_pretrain_block"])
    s_blocks, s_upb = int(cfg["stage2_blocks"]), int(cfg["stage2_updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    w = initial_w(width, seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(seed + 900000)
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]

    def task_grad(task):
        idx = rng.integers(0, len(x_tr[task]), batch)
        loss, gw, gc = kernel_loss_grad(x_tr[task][idx], y_tr[task][idx], w, c, horizon, active, inv[task], "A2", compute_grad_c=True)
        return gw, gc

    q = probe_losses(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    pretrain_actions = []
    prev_action = None
    fixed_actions = fixed_pretrain_actions(arm, p_blocks)
    rec_actions = list(rec["pretrain_action_sequence"])
    if len(rec_actions) != (0 if arm == "NO_PRETRAIN_JOINT" else p_blocks):
        bad.append(["pretrain_action_len", len(rec_actions)])
        return {"rid": rid, "bad": bad, "maxd": maxd}
    if arm != "NO_PRETRAIN_JOINT":
        for block in range(p_blocks):
            state = state_vec(q, block, p_blocks, prev_action)
            if fixed_actions is not None:
                expected_a = int(fixed_actions[block])
            else:
                with torch.no_grad():
                    expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
            if int(rec_actions[block]) != expected_a:
                bad.append(["pretrain_action", block, rec_actions[block], expected_a])
                break
            action = int(expected_a)
            pretrain_actions.append(action)
            task = CANDIDATES[action]
            for _ in range(p_upb):
                gw, gc = task_grad(task)
                w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            q = probe_losses(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
            prev_action = action
    trace = [{"block": 0, **{f"q{t}": q[i] for i, t in enumerate(ALL_TASKS)}, "val_pass_H": validation_H_pass(w, c, arrays, inv, cfg)}]
    for block in range(s_blocks):
        for _ in range(s_upb):
            grads = [task_grad(t) for t in EVAL_TASKS]
            w, c = adaptive_adam(w, c, opt, sum(g[0] for g in grads) / 3.0, sum(g[1] for g in grads) / 3.0, lr, clip)
        q = probe_losses(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
        trace.append({"block": block + 1, **{f"q{t}": q[i] for i, t in enumerate(ALL_TASKS)}, "val_pass_H": validation_H_pass(w, c, arrays, inv, cfg)})
    rec_trace = rec.get("eval_probe_trace") or []
    if len(rec_trace) != len(trace):
        bad.append(["trace_len", len(rec_trace), len(trace)])
    else:
        for t1, t2 in zip(trace, rec_trace):
            td = max(abs(t1[k] - float(t2[k])) for k in [f"q{t}" for t in ALL_TASKS])
            maxd = max(maxd, td)
            if t1["block"] != int(t2["block"]) or bool(t1["val_pass_H"]) != bool(t2["val_pass_H"]) or td > 1e-6:
                bad.append(["trace", t1["block"], td])
                break
    first_gate_update = None
    for entry in trace:
        if entry["val_pass_H"]:
            first_gate_update = int(entry["block"]) * s_upb
            break
    first_gate_value = int(first_gate_update if first_gate_update is not None else cfg["censored_update_value"])
    if rec["first_gate_update"] != first_gate_update or int(rec["first_gate_value"]) != first_gate_value:
        bad.append(["first_gate", first_gate_update, first_gate_value])
    fm = final_metrics(w, c, arrays, cfg)
    diag = diagnostics(w, c, arrays, inv, cfg)
    d = np.load(ck, allow_pickle=False)
    ck_diff = max(float(np.max(np.abs(np.asarray(d["w"]) - w))), float(np.max(np.abs(np.asarray(d["c"]) - c))))
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-6:
        bad.append(["checkpoint_state", ck_diff])
    md = abs(fm["combined_test_mean"] - rec["final_combined_test_mean"])
    for t in ALL_TASKS:
        for k in ("val_nmse", "val_mean", "val_pass", "test_nmse", "test_mean", "test_pass"):
            v = fm[f"{t}_{k}"]
            rv = rec["final_by_task"][t][k]
            if isinstance(v, (bool, np.bool_)):
                if bool(v) != bool(rv):
                    bad.append(["metric_bool", t, k])
            elif isinstance(v, float):
                dd = abs(v - float(rv)); md = max(md, dd)
                if isinstance(rv, (int, float)) and dd > 1e-6:
                    bad.append(["metric", t, k, dd])
            else:
                dd = float(np.max(np.abs(np.array(v, dtype=float) - np.array(rv, dtype=float)))); md = max(md, dd)
                if dd > 1e-6:
                    bad.append(["metric_list", t, k, dd])
    maxd = max(maxd, md)
    if int(fm["task_test_pass_count"]) != int(rec["task_test_pass_count"]) or int(fm["preexisting_test_pass_count"]) != int(rec["preexisting_test_pass_count"]):
        bad.append(["pass_counts"])
    for k, v in diag.items():
        dd = abs(v - float(rec["diagnostics"][k])); maxd = max(maxd, dd)
        if dd > 1e-6:
            bad.append(["diag", k, dd])
    if int(w.size + c.size) != int(rec["params"]):
        bad.append(["params"])
    if int(rec["pretrain_blocks"]) != p_blocks or int(rec["updates_per_pretrain_block"]) != p_upb or int(rec["stage2_blocks"]) != s_blocks or int(rec["stage2_updates_per_block"]) != s_upb or int(rec["episodes"]) != (int(cfg["episodes"]) if arm in RL_ARMS else 0):
        bad.append(["config_fields"])
    return {"rid": rid, "bad": bad, "maxd": maxd}


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [r for r, i in man["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    ds = ARCH / man["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [
        r["relative_path"] for r in arch
        if not (ARCH / r["relative_path"]).is_file()
        or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"]
        or raw_hash(ARCH / r["relative_path"]) != r["sha256"]
    ]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 46, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H08BS_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 18 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]
        rp = ARCH / "records" / f"{rid}.json"
        if not rp.is_file():
            gb.append([rid, "missing_record"])
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        recs[rid] = rec
        if rec.get("status") != "ok":
            gb.append([rid, "status"])
        if rec.get("model_checkpoint") != row["model_checkpoint"] or rec.get("model_checkpoint_sha256") != row["model_checkpoint_sha256"]:
            gb.append([rid, "model_mismatch"])
        if (rec.get("policy_checkpoint") or "") != (row.get("policy_checkpoint") or "") or (rec.get("policy_checkpoint_sha256") or "") != (row.get("policy_checkpoint_sha256") or ""):
            gb.append([rid, "policy_mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    tasks = [(rid, recs[rid]) for rid in sorted(recs)]
    maxd = 0.0
    qb = []
    if tasks:
        with ProcessPoolExecutor(max_workers=min(5, int(cfg["workers"]))) as ex:
            for res in ex.map(verify_one, tasks):
                maxd = max(maxd, res["maxd"])
                if res["bad"]:
                    qb.extend([res["rid"], res["bad"][:4]])
    check("checkpoint_policy_trace_metrics_diagnostics_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "h_first_gate_median": float(statistics.median([r["first_gate_value"] for r in rs])),
            "h_gated_count": int(sum(r["first_gate_update"] is not None for r in rs)),
            "h_censored_count": int(sum(r["first_gate_update"] is None for r in rs)),
            "h_final_test_pass_count": int(sum(r["final_by_task"]["taskH"]["test_pass"] for r in rs)),
            "preexisting_test_pass_count": int(sum(r["preexisting_test_pass_count"] for r in rs)),
            "all_three_test_pass_count": int(sum(1 for r in rs if all(r["final_by_task"][t]["test_pass"] for t in EVAL_TASKS))),
            "median_p1_test_mean": float(statistics.median([r["final_by_task"]["taskP1"]["test_mean"] for r in rs])),
            "median_p2_test_mean": float(statistics.median([r["final_by_task"]["taskP2"]["test_mean"] for r in rs])),
            "median_h_test_mean": float(statistics.median([r["final_by_task"]["taskH"]["test_mean"] for r in rs])),
            "median_combined_test_mean": float(statistics.median([r["final_combined_test_mean"] for r in rs])),
            "median_profile_overlap_H_vs_P12": float(statistics.median([r["diagnostics"]["profile_overlap_H_vs_P12"] for r in rs])),
            "median_top4_jaccard_H_vs_P12": float(statistics.median([r["diagnostics"]["top4_jaccard_H_vs_P12"] for r in rs])),
            "median_effective_neurons_H": float(statistics.median([r["diagnostics"]["effective_neurons_H"] for r in rs])),
            "median_w_l1_mass": float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rs])),
            "median_effective_rank_w": float(statistics.median([r["diagnostics"]["effective_rank_w"] for r in rs])),
            "pretrain_sequences_by_seed": {str(r["seed"]): r["pretrain_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    ref = summary["NO_PRETRAIN_JOINT"]
    criteria, verdicts = {}, {}
    any_supported = False
    any_rl_supported = False
    for arm in cfg["arms"]:
        if arm == "NO_PRETRAIN_JOINT":
            continue
        a = summary[arm]
        acq = bool(a["h_first_gate_median"] < ref["h_first_gate_median"] and a["h_final_test_pass_count"] >= ref["h_final_test_pass_count"])
        old_ok = bool(a["preexisting_test_pass_count"] == 6)
        circ = bool(a["median_profile_overlap_H_vs_P12"] >= float(cfg["thresholds"]["profile_overlap"]) and a["median_top4_jaccard_H_vs_P12"] >= float(cfg["thresholds"]["top4_jaccard"]))
        supported = bool(acq and old_ok and circ)
        criteria[arm] = {"acquisition_cost_reduced": acq, "old_tasks_retained": old_ok, "circuit_reuse_evidence": circ, "arm_supported": supported}
        verdicts[arm] = f"H08_{arm}_BASIS_TRANSFER_SUPPORTED" if supported else f"H08_{arm}_BASIS_TRANSFER_NOT_SUPPORTED"
        any_supported = any_supported or supported
        if arm in RL_ARMS:
            any_rl_supported = any_rl_supported or supported
    verdicts["any_supported"] = "H08_BASIS_TRANSFER_ANY_SUPPORTED" if any_supported else "H08_BASIS_TRANSFER_ANY_NOT_SUPPORTED"
    verdicts["overall_rl"] = "H08_RL_BASIS_SELECTION_V6_SUPPORTED" if any_rl_supported else "H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 18 or ana["prior_learning_attempts"] != 2414 or ana["cumulative_learning_attempts"] != 2432:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} criteria={criteria} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h08_rl_basis_selection_v6", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 18,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
