"""Independent verifier for h06_rl_credit_v1 (evaluation replay + diagnostics, parallel)."""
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
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402

OUT = ROOT / "experiments" / "h06_rl_credit_v1"
CFG = ROOT / "configs" / "h06_rl_credit_v1.json"
MAN = OUT / "h06rlc_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_rl_credit_v1"))
DATASET_PATH = ARCH / "data" / "h06rlc_dataset.npz"
TASKS = ("taskA", "taskB", "taskC")
FIXED_ACTIONS = {"FIXED_R0": 0, "FIXED_R1": 1, "FIXED_R2": 2, "FIXED_R4": 4}
RL_ARMS = ("REINFORCE_TERMINAL", "REINFORCE_SHAPED", "A2C_GAE95", "PPO_GAE95", "PPO_GAE95_KL", "PPO_GAE95_BEST3")
CONTRASTS = (
    ("shaping_vs_terminal", "REINFORCE_SHAPED", "REINFORCE_TERMINAL"),
    ("gae_vs_shaping", "A2C_GAE95", "REINFORCE_SHAPED"),
    ("ppo_vs_a2c", "PPO_GAE95", "A2C_GAE95"),
    ("kl_vs_ppo", "PPO_GAE95_KL", "PPO_GAE95"),
    ("best3_vs_ppo", "PPO_GAE95_BEST3", "PPO_GAE95"),
)
HIDDEN = list(range(12))


class PolicyNet(nn.Module):
    def __init__(self, state_dim=9, hidden=32, n_actions=4):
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


def probe_losses3(w, c, x_probe, y_probe, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    out = []
    for tid, task in enumerate(TASKS):
        pred = kernel_forward(x_probe[tid], w, c, horizon, "A2")
        nm = nmse_outputs(pred, y_probe[task], inv[task], active)
        out.append(float(np.mean(nm)))
    return out[0], out[1], out[2]


def state_vec(q1, q2, q3, stage, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q1), math.log1p(q2), math.log1p(q3), float(stage), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def forward_intervene(x, w, c, neuron_ablate=None):
    from src.model_kernel_v1 import READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs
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
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    width = int(cfg["width"])
    arrays = {}
    for task_name in TASKS:
        tid = TASKS.index(task_name)
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            arrays[f"x_{split}_{task_name}"] = embed(data[f"raw_{split}"], width, tid)
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in TASKS}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in TASKS}
    arrays["x_probe"] = [arrays[f"x_probe_{t}"] for t in TASKS]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in TASKS}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in TASKS}
    return arrays


def final_metrics_replay(w, c, arrays, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    inv = arrays["inv"]
    out = {}
    for task in TASKS:
        for split in ("validation", "test"):
            x = arrays[f"x_{split}_{task}"]
            y = arrays[f"y_{task}_{split}"]
            vv = [float(v) for v in nmse_outputs(kernel_forward(x, w, c, horizon, "A2"), y, inv[task], active)]
            tag = "val" if split == "validation" else "test"
            out[f"{task}_{tag}_nmse"] = vv
            out[f"{task}_{tag}_mean"] = float(np.mean(vv))
            out[f"{task}_{tag}_pass"] = bool(np.all(np.array(vv) <= gate))
    out["combined_test_mean"] = sum(out[f"{t}_test_mean"] for t in TASKS) / 3.0
    out["task_test_pass_count"] = sum(int(out[f"{t}_test_pass"]) for t in TASKS)
    out["all_three_test_pass"] = bool(all(out[f"{t}_test_pass"] for t in TASKS))
    return out


def diagnostics_replay(w, c, arrays, inv, cfg):
    active = tuple(int(v) for v in cfg["active_times"])
    profs, tops, effs = [], [], []
    for task in TASKS:
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = nmse_outputs(forward_intervene(x_val, w, c), y_val, inv[task], active)
        I = np.empty((12, 3))
        for idx, j in enumerate(HIDDEN):
            I[idx] = nmse_outputs(forward_intervene(x_val, w, c, neuron_ablate=j), y_val, inv[task], active) - base
        pos = np.maximum(I.mean(axis=1), 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(12)
        eff, _ = entropy_eff(pos)
        profs.append(prof)
        tops.append(set(int(j) for j in np.argsort(-prof)[:4]))
        effs.append(float(eff))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    sv = np.linalg.svd(w, compute_uv=False)
    pp = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = pp[pp > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    return {
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "profile_overlap_A_vs_C": float(np.sum(np.minimum(profs[0], profs[2]))),
        "profile_overlap_B_vs_C": float(np.sum(np.minimum(profs[1], profs[2]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "top4_jaccard_A_vs_C": jaccard(tops[0], tops[2]),
        "top4_jaccard_B_vs_C": jaccard(tops[1], tops[2]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1], "effective_neurons_C": effs[2],
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    arrays = build_arrays()
    inv = arrays["inv"]
    ratios = [int(v) for v in cfg["ratios"]]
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
        policy = PolicyNet(9, int(cfg["policy_hidden"]), 4)
        policy.load_state_dict(torch.load(pp, map_location="cpu"))
        policy.eval()
        if len(rec.get("episode_returns") or []) != int(cfg["episodes"]):
            bad.append(["episode_returns_len"])
    elif rec.get("episode_returns") is not None or rec.get("policy_checkpoint") is not None:
        bad.append(["baseline_extra_policy"])
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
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

    for _ in range(int(cfg["phase1_updates"])):
        gw, gc = task_grad("taskA")
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    q1, q2, q3 = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    trace = [{"step": 0, "stage": -1, "q1": q1, "q2": q2, "q3": q3, "J": (q1 + q2 + q3) / 3.0}]
    rec_actions = list(rec["eval_action_sequence"])
    rec_ratios = list(rec.get("eval_ratio_sequence") or [])
    if len(rec_actions) != 2 * blocks:
        return {"rid": rid, "bad": [["action_len"]], "maxd": maxd}
    prev_action = None
    for stage in range(2):
        old = TASKS[:stage + 1]
        current = TASKS[stage + 1]
        for block in range(blocks):
            state = state_vec(q1, q2, q3, stage, block, blocks, prev_action)
            if arm in FIXED_ACTIONS:
                expected_r = int(FIXED_ACTIONS[arm])
                expected_a = int(ratios.index(expected_r))
            else:
                with torch.no_grad():
                    expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
                expected_r = int(ratios[expected_a])
            gidx = stage * blocks + block
            if int(rec_actions[gidx]) != expected_a:
                bad.append(["action", gidx, rec_actions[gidx], expected_a])
                break
            if len(rec_ratios) != len(rec_actions) or int(rec_ratios[gidx]) != expected_r:
                bad.append(["ratio", gidx, rec_ratios[gidx] if len(rec_ratios) == len(rec_actions) else None, expected_r])
                break
            action = int(expected_a)
            for _ in range(upb):
                gw, gc = task_grad(current)
                for i in range(int(expected_r)):
                    old_task = old[i % len(old)]
                    grw, grc = task_grad(old_task)
                    gw = gw + grw
                    gc = gc + grc
                denom = 1 + int(expected_r)
                w, c = adaptive_adam(w, c, opt, gw / denom, gc / denom, lr, clip)
            q1b, q2b, q3b = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
            trace.append({"step": stage * blocks + block + 1, "stage": stage, "q1": q1b, "q2": q2b, "q3": q3b, "J": (q1b + q2b + q3b) / 3.0})
            prev_action = action
            q1, q2, q3 = q1b, q2b, q3b
    rec_trace = rec.get("eval_probe_trace") or []
    if len(rec_trace) != len(trace):
        bad.append(["trace_len", len(rec_trace), len(trace)])
    else:
        for t1, t2 in zip(trace, rec_trace):
            td = max(abs(t1[k] - float(t2[k])) for k in ("q1", "q2", "q3", "J"))
            maxd = max(maxd, td)
            if t1["step"] != int(t2["step"]) or t1["stage"] != int(t2["stage"]) or td > 1e-6:
                bad.append(["trace", t1["step"], td])
                break
    fm = final_metrics_replay(w, c, arrays, cfg)
    diag = diagnostics_replay(w, c, arrays, inv, cfg)
    d = np.load(ck, allow_pickle=False)
    ck_diff = max(float(np.max(np.abs(np.asarray(d["w"]) - w))), float(np.max(np.abs(np.asarray(d["c"]) - c))))
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-6:
        bad.append(["checkpoint_state", ck_diff])
    md = abs(fm["combined_test_mean"] - rec["final_combined_test_mean"])
    for t in TASKS:
        for k in ("val_nmse", "val_mean", "val_pass", "test_nmse", "test_mean", "test_pass"):
            v = fm[f"{t}_{k}"]
            rv = rec["final_by_task"][t][k]
            if isinstance(v, (bool, np.bool_)):
                if bool(v) != bool(rv):
                    bad.append(["metric_bool", t, k])
            elif isinstance(v, float):
                dd = abs(v - float(rv)); md = max(md, dd)
                if dd > 1e-6:
                    bad.append(["metric", t, k, dd])
            else:
                dd = float(np.max(np.abs(np.array(v, dtype=float) - np.array(rv, dtype=float)))); md = max(md, dd)
                if dd > 1e-6:
                    bad.append(["metric_list", t, k, dd])
    maxd = max(maxd, md)
    if int(fm["task_test_pass_count"]) != int(rec["task_test_pass_count"]) or bool(fm["all_three_test_pass"]) != bool(rec["all_three_test_pass"]):
        bad.append(["pass_counts"])
    for k, v in diag.items():
        dd = abs(v - float(rec["diagnostics"][k])); maxd = max(maxd, dd)
        if dd > 1e-6:
            bad.append(["diag", k, dd])
    if int(w.size + c.size) != int(rec["params"]):
        bad.append(["params"])
    if int(rec["episodes"]) != (int(cfg["episodes"]) if arm in RL_ARMS else 0):
        bad.append(["episodes"])
    if (int(rec["blocks_per_stage"]) != blocks or int(rec["updates_per_block"]) != upb
            or int(rec["phase1_updates"]) != int(cfg["phase1_updates"])
            or int(rec["phase2_updates"]) != int(cfg["phase2_updates"])
            or int(rec["updates_total"]) != int(cfg["phase1_updates"]) + 2 * int(cfg["phase2_updates"])):
        bad.append(["config_fields"])
    return {"rid": rid, "bad": bad, "maxd": maxd}


def build_summary(records, cfg):
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        tr = [r["train_return_last10"] for r in rs if r["train_return_last10"] is not None]
        summary[arm] = {
            "n": len(rs),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "all_three_pass_count": int(sum(r["all_three_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "median_overlap_A_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_overlap_A_C": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_C"]),
            "median_overlap_B_C": med(lambda r: r["diagnostics"]["profile_overlap_B_vs_C"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_effective_neurons_C": med(lambda r: r["diagnostics"]["effective_neurons_C"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "ratio_sequences_by_seed": {str(r["seed"]): r["eval_ratio_sequence"] for r in rs},
            "episode_returns_by_seed": {str(r["seed"]): r["episode_returns"] for r in rs if r["episode_returns"] is not None},
            "median_train_return_last10": float(statistics.median(tr)) if tr else None,
            "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    return summary


def evaluate_criteria(summary, cfg):
    base = summary["FIXED_R0"]
    fixed_bases = ("FIXED_R0", "FIXED_R1", "FIXED_R2", "FIXED_R4")

    def retention_improved(a):
        return bool(
            a["median_A_test_mean"] < base["median_A_test_mean"]
            and a["median_B_test_mean"] < base["median_B_test_mean"]
            and a["A_test_pass_count"] >= base["A_test_pass_count"]
            and a["B_test_pass_count"] >= base["B_test_pass_count"]
        )

    def acquisition_preserved(a):
        return bool(a["median_C_test_mean"] <= base["median_C_test_mean"] and a["C_test_pass_count"] >= base["C_test_pass_count"])

    criteria = {"fixed": {}, "rl": {}, "contrasts": {}}
    verdicts = {"fixed": {}, "rl": {}, "contrasts": {}}
    for fb in fixed_bases:
        if fb == "FIXED_R0":
            criteria["fixed"][fb] = {"reference": True}
            verdicts["fixed"][fb] = "H06_FIXED_R0_REFERENCE"
        else:
            b = summary[fb]
            ret, acq = retention_improved(b), acquisition_preserved(b)
            supported = bool(ret and acq)
            criteria["fixed"][fb] = {"retention_improved": ret, "acquisition_preserved": acq, "arm_supported": supported}
            verdicts["fixed"][fb] = f"H06_FIXED_{fb.split('_')[1]}_SUPPORTED" if supported else f"H06_FIXED_{fb.split('_')[1]}_NOT_SUPPORTED"
    for arm in RL_ARMS:
        a = summary[arm]
        ret, acq = retention_improved(a), acquisition_preserved(a)
        beats = {}
        for fb in fixed_bases:
            b = summary[fb]
            beats[f"beats_{fb.lower()}"] = bool(a["task_test_pass_count"] >= b["task_test_pass_count"] and a["median_combined_test_mean"] < b["median_combined_test_mean"])
        beats_all = bool(all(beats.values()))
        supported = bool(ret and acq and beats_all)
        criteria["rl"][arm] = {"retention_improved": ret, "acquisition_preserved": acq, **beats, "beats_all_fixed": beats_all, "arm_supported": supported}
        verdicts["rl"][arm] = f"H06_RL_{arm}_CREDIT_SUPPORTED" if supported else f"H06_RL_{arm}_CREDIT_NOT_SUPPORTED"
    for name, first, second in CONTRASTS:
        a, b = summary[first], summary[second]
        ok = bool(a["task_test_pass_count"] >= b["task_test_pass_count"] and a["median_combined_test_mean"] < b["median_combined_test_mean"])
        criteria["contrasts"][name] = {"first": first, "second": second, "supported": ok}
        verdicts["contrasts"][name] = f"H06_CREDIT_{name.upper()}_SUPPORTED" if ok else f"H06_CREDIT_{name.upper()}_NOT_SUPPORTED"
    any_supported = any(criteria["rl"][arm]["arm_supported"] for arm in RL_ARMS)
    verdicts["overall"] = "H06_RL_CREDIT_V1_SUPPORTED" if any_supported else "H06_RL_CREDIT_V1_NOT_SUPPORTED"
    return criteria, verdicts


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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 79, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06RLC_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 30 else [["grid", len(runs)]]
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
    records = [recs[f"H06RLC_{a}_s{int(s)}"] for a in cfg["arms"] for s in cfg["model_seeds"]]
    summary = build_summary(records, cfg)
    criteria, verdicts = evaluate_criteria(summary, cfg)
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 30 or ana["prior_learning_attempts"] != 3403 or ana["cumulative_learning_attempts"] != 3433:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts['overall']} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_rl_credit_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 30,
        "replay_meta_training": False,
        "replay_limitation": "Meta-training trajectories are not replayed; the verifier replays every evaluation episode, greedy policy action, checkpoint state, trace, metrics and diagnostics from saved checkpoints/policy, then recomputes summary/criteria/verdicts and ledger counts.",
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
