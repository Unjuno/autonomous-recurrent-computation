"""Independent verifier for h06_gate_triggered_replay_v1 (evaluation replay + diagnostics, parallel)."""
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
from src.h16_sync_model import CoupledSyncARC, N_HIDDEN  # noqa: E402
from src.h10_arc_jepa_v2_model import phi as _phi  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
OUT = ROOT / "experiments" / "h06_gate_triggered_replay_v1"
CFG = ROOT / "configs" / "h06_gate_triggered_replay_v1.json"
MAN = OUT / "h06rg_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_gate_triggered_replay_v1"))
DATASET_PATH = ARCH / "data" / "h06rg_dataset.npz"
RL_ARMS = ("REINFORCE",)
FIXED_ACTION = {"NO_REPLAY": 0, "REPLAY_R1": 1, "GATE_R1": 0, "GATE_R4": 0, "GATE_R8": 0}


class PolicyNet(nn.Module):
    def __init__(self, state_dim=7, hidden=32, n_actions=4):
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


def create_model(cfg, seed):
    torch.manual_seed(int(seed))
    return CoupledSyncARC(int(cfg["width"]), int(cfg["horizon"]), int(seed), sync=False, aux=False, read_steps=tuple(int(v) for v in cfg["read_steps"]), n_phase=4)


def initial_w(width, seed):
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr, clip=1.0):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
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
    active = (1, 3, 5)
    out = []
    for tid, task in enumerate(("taskA", "taskB")):
        pred = kernel_forward(x_probe[tid], w, c, horizon, "A2")
        nm = nmse_outputs(pred, y_probe[task], inv[task], active)
        out.append(float(np.mean(nm)))
    return out[0], out[1], 0.0


def state_vec(qA, qB, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(qA), math.log1p(qB), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def forward_intervene(model, x_np, neuron_ablate=None, temporal_boundary=None):
    x = torch.tensor(x_np, dtype=torch.float32)
    h = x
    outs = []
    with torch.no_grad():
        for step in range(1, model.horizon + 1):
            h = _phi(h @ model.W.T)
            if neuron_ablate is not None:
                h[:, neuron_ablate] = 0.0
            if temporal_boundary is not None and step == temporal_boundary:
                h[:, :N_HIDDEN] = 0.0
            if step in model.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return torch.stack(outs, dim=1).numpy().astype(np.float64)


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
    for task_name, tid in (("taskA", 0), ("taskB", 1)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            x = np.zeros((len(data[f"raw_{split}"]), width))
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
            arrays[f"x_{split}_{task_name}"] = x
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB")}
    arrays["x_probe"] = [arrays[f"x_probe_{t}"] for t in ("taskA", "taskB")]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in ("taskA", "taskB")}
    return arrays


def diagnostics(model, arrays, inv):
    profs, tops, effs, paths = [], [], [], []
    for task in ("taskA", "taskB"):
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = np.mean((forward_intervene(model, x_val) - y_val) ** 2, axis=0) * inv[task]
        I = np.empty((N_HIDDEN, 3))
        for j in range(N_HIDDEN):
            I[j] = np.mean((forward_intervene(model, x_val, neuron_ablate=j) - y_val) ** 2, axis=0) * inv[task] - base
        pos = np.maximum(I.mean(axis=1), 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(N_HIDDEN)
        eff, _ = entropy_eff(pos)
        profs.append(prof)
        tops.append(set(int(j) for j in np.argsort(-prof)[:4]))
        effs.append(float(eff))
        T = np.empty(5)
        for b in range(1, 6):
            T[b - 1] = float(np.mean(np.mean((forward_intervene(model, x_val, temporal_boundary=b) - y_val) ** 2, axis=0) * inv[task] - base))
        eff_paths, _ = entropy_eff(np.maximum(T, 0.0))
        paths.append(float(eff_paths))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    g = {}
    for task in ("taskA", "taskB"):
        pred, _ = model(torch.tensor(arrays[f"x_train_{task}"], dtype=torch.float32))
        loss = (((pred - torch.tensor(arrays[f"y_{task}_train"], dtype=torch.float32)) ** 2) * torch.tensor(inv[task], dtype=torch.float32)).mean()
        g[task] = torch.autograd.grad(loss, model.W)[0].detach().numpy().astype(np.float64).copy()
    cos_ab = float(np.dot(g["taskA"].ravel(), g["taskB"].ravel()) / (np.linalg.norm(g["taskA"]) * np.linalg.norm(g["taskB"])))
    ua = np.linalg.svd(g["taskA"], full_matrices=False)[0][:, :4]
    ub = np.linalg.svd(g["taskB"], full_matrices=False)[0][:, :4]
    sv = np.linalg.svd(ua.T @ ub, compute_uv=False)
    min_angle = float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0))))
    proj_b = float(np.linalg.norm(ua.T @ g["taskB"]) / np.linalg.norm(g["taskB"]))
    w = model.W.detach().numpy().astype(np.float64)
    p = np.linalg.svd(w, compute_uv=False)
    pp = p * p / max(float(np.sum(p * p)), 1e-300)
    nz = pp[pp > 0]
    return {
        "cos_AB": cos_ab, "min_principal_angle_deg": min_angle, "proj_B_on_UA4": proj_b,
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1],
        "effective_temporal_paths_A": paths[0], "effective_temporal_paths_B": paths[1],
        "w_l1_mass": float(np.mean(np.abs(w))),
        "effective_rank_w": float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0,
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
        policy = PolicyNet(7, int(cfg["policy_hidden"]), 4)
        policy.load_state_dict(torch.load(pp, map_location="cpu"))
        policy.eval()
        if len(rec.get("episode_returns") or []) != int(cfg["episodes"]):
            bad.append(["episode_returns_len"])
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = (1, 3, 5)
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    ratios = [int(v) for v in cfg["ratios"]]
    x_tr, y_tr = arrays["x_tr"] if "x_tr" in arrays else {}, {}
    x_tr = {t: arrays[f"x_train_{t}"] for t in ("taskA", "taskB")}
    y_tr = {t: arrays[f"y_{t}_train"] for t in ("taskA", "taskB")}
    w = initial_w(width, seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(seed + 900000)

    def task_grad(task):
        idx = rng.integers(0, len(x_tr[task]), batch)
        loss, gw, gc = kernel_loss_grad(x_tr[task][idx], y_tr[task][idx], w, c, horizon, active, inv[task], "A2", compute_grad_c=True)
        return gw, gc

    for _ in range(int(cfg["phase1_updates"])):
        gw, gc = task_grad("taskA")
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    qA, qB, _ = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    trace = [{"block": 0, "qA": qA, "qB": qB}]
    rec_actions = list(rec["eval_action_sequence"])
    if len(rec_actions) != blocks:
        return {"rid": rid, "bad": [["action_len"]], "maxd": maxd}
    prev_action = None
    replay_counts = []
    for block in range(blocks):
        state = state_vec(qA, qB, block, blocks, prev_action)
        if arm in FIXED_ACTION:
            expected_a = int(FIXED_ACTION[arm])
        else:
            with torch.no_grad():
                expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
        if int(rec_actions[block]) != expected_a:
            bad.append(["action", block, rec_actions[block], expected_a])
            break
        action = int(expected_a)
        r = ratios[action]
        if arm.startswith("GATE_"):
            vB_blk = float(np.mean(nmse_outputs(kernel_forward(arrays["x_validation_taskB"], w, c, horizon, "A2"), arrays["y_taskB_validation"], inv["taskB"], active)))
            r = int(cfg["gate_replay_high"][arm]) if vB_blk <= float(cfg["gate"]) else 0
        replay_counts.append(int(r))
        for _ in range(upb):
            gwB, gcB = task_grad("taskB")
            gw, gc = gwB.copy(), gcB.copy()
            if arm == "B_WEIGHTED":
                gwA, gcA = task_grad("taskA")
                gw = (gwA + 2.0 * gwB) / 3.0
                gc = (gcA + 2.0 * gcB) / 3.0
                w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            else:
                buf = int(arm.split("_")[1]) if arm.startswith("BUFFER_") else len(x_tr["taskA"])
                for _ in range(r):
                    idxA = rng.integers(0, buf, batch)
                    _, gwA, gcA = kernel_loss_grad(x_tr["taskA"][torch.from_numpy(idxA)], y_tr["taskA"][torch.from_numpy(idxA)], w, c, horizon, (1, 3, 5), inv["taskA"], "A2", compute_grad_c=True)
                    gw = gw + gwA
                    gc = gc + gcA
                w, c = adaptive_adam(w, c, opt, gw / (1 + r), gc / (1 + r), lr, clip)
        qA2, qB2, _ = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
        trace.append({"block": block + 1, "qA": qA2, "qB": qB2})
        prev_action = action
        qA, qB = qA2, qB2
    rec_trace = rec.get("eval_probe_trace") or []
    if len(rec_trace) != len(trace):
        bad.append(["trace_len", len(rec_trace), len(trace)])
    else:
        for t1, t2 in zip(trace, rec_trace):
            td = max(abs(t1[k] - float(t2[k])) for k in ("qA", "qB"))
            maxd = max(maxd, td)
            if t1["block"] != int(t2["block"]) or td > 1e-6:
                bad.append(["trace", t1["block"], td])
                break
    torch.manual_seed(seed)
    model = create_model(cfg, seed)
    with torch.no_grad():
        model.W.copy_(torch.tensor(w, dtype=torch.float32))
    gate = float(cfg["gate"])
    active = (1, 3, 5)
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            pred = kernel_forward(arrays[f"x_{split}_{task_name}"], w, c, horizon, "A2")
            nm = np.mean((pred[:, list(active)] - arrays[f"y_{task_name}_{split}"]) ** 2, axis=0) * inv[task_name]
            tag = "val" if split == "validation" else "test"
            rv = rec["final_by_task"][task_name]
            d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
            maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
            if d > 1e-6:
                bad.append(["nmse", task_name, tag, d])
            if bool(np.all(nm <= gate)) != bool(rv[f"{tag}_pass"]):
                bad.append(["pass", task_name, tag])
    diag = diagnostics(model, arrays, inv)
    for k, v in diag.items():
        d = abs(v - float(rec["diagnostics"][k]))
        maxd = max(maxd, d)
        if d > 1e-6:
            bad.append(["diag", k, d])
    if [int(x) for x in replay_counts] != [int(x) for x in rec["replay_counts"]]:
        bad.append(["replay_counts", replay_counts[:5], rec["replay_counts"][:5]])
    saved = np.load(ck, allow_pickle=False)
    dw = float(np.max(np.abs(np.asarray(saved["w"]) - w)))
    dc = float(np.max(np.abs(np.asarray(saved["c"]) - c)))
    maxd = max(maxd, dw, dc)
    if max(dw, dc) > 1e-6:
        bad.append(["checkpoint_state", dw, dc])
    if int(w.size + c.size) != int(rec["params"]):
        bad.append(["params"])
    if int(rec["episodes"]) != (int(cfg["episodes"]) if arm in RL_ARMS else 0):
        bad.append(["episodes"])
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 28, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06RG_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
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
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "both_tasks_pass_count": int(sum(r["both_tasks_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "mean_replay_on_fraction": float(np.mean([np.mean([1.0 if x > 0 else 0.0 for x in r["replay_counts"]]) for r in rs])),
            "median_cos_AB": med(lambda r: r["diagnostics"]["cos_AB"]),
            "median_min_principal_angle_deg": med(lambda r: r["diagnostics"]["min_principal_angle_deg"]),
            "median_profile_overlap_A_vs_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]), "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    base = summary["NO_REPLAY"]
    criteria = {}
    for arm in cfg["arms"]:
        if arm == "NO_REPLAY":
            continue
        a = summary[arm]
        ret = bool(a["median_A_test_mean"] < base["median_A_test_mean"] and a["A_test_pass_count"] >= base["A_test_pass_count"])
        acq = bool(a["median_B_test_mean"] <= base["median_B_test_mean"] and a["B_test_pass_count"] >= base["B_test_pass_count"])
        comp = bool(a["both_tasks_pass_count"] >= base["both_tasks_pass_count"] and a["median_combined_test_mean"] < base["median_combined_test_mean"])
        criteria[arm] = {"retention_improved": ret, "acquisition_preserved": acq, "composite_improved": comp, "arm_supported": bool(ret and acq and comp)}
    bufs = ("BUFFER_64", "BUFFER_256", "BUFFER_1024", "BUFFER_2048")
    buffer_monotone = bool(all(summary[bufs[i]]["median_A_test_mean"] >= summary[bufs[i + 1]]["median_A_test_mean"] for i in range(3)))
    capacity_matters = bool(criteria["BUFFER_2048"]["arm_supported"] and summary["BUFFER_2048"]["median_combined_test_mean"] < summary["BUFFER_64"]["median_combined_test_mean"])
    b_weighted_better = bool(summary["B_WEIGHTED"]["median_combined_test_mean"] < summary["BUFFER_2048"]["median_combined_test_mean"])
    verdicts = {arm: ("H06RP_" + arm + ("_SUPPORTED" if criteria[arm]["arm_supported"] else "_NOT_SUPPORTED")) for arm in criteria}
    verdicts["buffer_monotone"] = "H06_BUFFER_CAPACITY_MONOTONE" if buffer_monotone else "H06_BUFFER_CAPACITY_NOT_MONOTONE"
    verdicts["capacity_matters"] = "H06_BUFFER_CAPACITY_MATTERS" if capacity_matters else "H06_BUFFER_CAPACITY_NO_EFFECT"
    verdicts["b_weighted_better"] = "H06_B_WEIGHTED_BETTER" if b_weighted_better else "H06_B_WEIGHTED_NOT_BETTER"
    verdicts["overall"] = "H06_REPLAY_CAPACITY_V1_SUPPORTED" if capacity_matters else "H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 18 or ana["prior_learning_attempts"] != 2902 or ana["cumulative_learning_attempts"] != 2920:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_gate_triggered_replay_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
