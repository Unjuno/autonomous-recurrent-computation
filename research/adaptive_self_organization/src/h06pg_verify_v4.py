"""Independent verifier for h06_rl_plasticity_gating_v1."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys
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
OUT = ROOT / "experiments" / "h06_rl_plasticity_gating_v1"
CFG = ROOT / "configs" / "h06_rl_plasticity_gating_v1.json"
MAN = OUT / "h06pg_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_rl_plasticity_gating_v1"))
TASKS = ("taskA", "taskB", "taskC")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
FIXED_ACTION = {"FIXED_ALL": 0, "FIXED_W_ONLY": 1, "FIXED_C_ONLY": 2, "FIXED_FREEZE": 3}


class PolicyNet(nn.Module):
    def __init__(self, state_dim=8, hidden=32, n_actions=3):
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


def state_vec(la, lb, lc, stage, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(la), math.log1p(lb), math.log1p(lc), float(stage), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def final_metrics(w, c, arrays, cfg):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    inv = arrays["inv"]
    out = {}
    for tid, task in enumerate(TASKS):
        xv = embed(arrays["raw_validation"], width, tid)
        xt = embed(arrays["raw_test"], width, tid)
        vv = [float(v) for v in nmse_outputs(kernel_forward(xv, w, c, horizon, "A2"), arrays[f"y_{task}_validation"], inv[task], active)]
        tt = [float(v) for v in nmse_outputs(kernel_forward(xt, w, c, horizon, "A2"), arrays[f"y_{task}_test"], inv[task], active)]
        out[task] = {
            "val_nmse": vv, "test_nmse": tt,
            "val_mean": float(np.mean(vv)), "test_mean": float(np.mean(tt)),
            "val_pass": bool(np.all(np.array(vv) <= gate)),
            "test_pass": bool(np.all(np.array(tt) <= gate)),
        }
    out["combined_val_mean"] = (out["taskA"]["val_mean"] + out["taskB"]["val_mean"] + out["taskC"]["val_mean"]) / 3.0
    out["combined_test_mean"] = (out["taskA"]["test_mean"] + out["taskB"]["test_mean"] + out["taskC"]["test_mean"]) / 3.0
    out["task_val_pass_count"] = sum(int(out[t]["val_pass"]) for t in TASKS)
    out["task_test_pass_count"] = sum(int(out[t]["test_pass"]) for t in TASKS)
    return out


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
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    arrays = {"raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for task_name in TASKS:
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
    arrays["x_tr"] = {task_name: embed(data["raw_train"], width, tid) for tid, task_name in enumerate(TASKS)}
    arrays["y_tr"] = {task_name: arrays[f"y_{task_name}_train"] for task_name in TASKS}
    arrays["x_probe"] = [embed(data["raw_probe"], width, tid) for tid in range(3)]
    arrays["y_probe"] = {task_name: arrays[f"y_{task_name}_probe"] for task_name in TASKS}
    inv = {task_name: 1.0 / arrays[f"y_{task_name}_train"].var(axis=0, ddof=0) for task_name in TASKS}
    arrays["inv"] = inv
    p1_updates, blocks, upb = int(cfg["phase1_updates"]), int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    expected = {f"H06PG_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 21 else [["grid", len(runs)]]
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
    qb = []
    maxd = 0.0
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]
    x_probe, y_probe = arrays["x_probe"], arrays["y_probe"]
    for rid, rec in recs.items():
        arm = rec["arm"]
        seed = int(rec["seed"])
        ck = ARCH / rec["model_checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["model_checkpoint_sha256"]:
            qb.append([rid, "model_hash"])
            continue
        policy = None
        if arm in RL_ARMS:
            pp = ARCH / rec["policy_checkpoint"]
            if not pp.is_file() or raw_hash(pp) != rec["policy_checkpoint_sha256"]:
                qb.append([rid, "policy_hash"])
                continue
            policy = PolicyNet(9, int(cfg["policy_hidden"]), 4)
            policy.load_state_dict(torch.load(pp, map_location="cpu"))
            policy.eval()
            if len(rec.get("episode_returns") or []) != int(cfg["episodes"]):
                qb.append([rid, "episode_returns_len"])
            if int(rec.get("episodes", -1)) != int(cfg["episodes"]):
                qb.append([rid, "episodes_field"])
        else:
            if rec.get("episode_returns") is not None or rec.get("policy_checkpoint") is not None:
                qb.append([rid, "baseline_extra_policy"])
            if int(rec.get("episodes", -1)) != 0:
                qb.append([rid, "episodes_field"])
        if int(rec["width"]) != width or int(rec["horizon"]) != horizon or int(rec["blocks_per_stage"]) != blocks or int(rec["updates_per_block"]) != upb or int(rec["phase1_updates"]) != p1_updates or int(rec["updates_total"]) != p1_updates + 2 * blocks * upb:
            qb.append([rid, "config_fields"])
        w = initial_w(width, seed)
        c = np.zeros((width, 8), dtype=np.float64)
        opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
        rng = np.random.default_rng(seed + 900000)

        def task_grad(task):
            idx = rng.integers(0, len(x_tr[task]), batch)
            loss, gw, gc = kernel_loss_grad(x_tr[task][idx], y_tr[task][idx], w, c, horizon, active, inv[task], "A2", compute_grad_c=True)
            return gw, gc

        for _ in range(p1_updates):
            gw0, gc0 = task_grad("taskA")
            w, c = adaptive_adam(w, c, opt, gw0, gc0, lr, clip)
        la, lb, lc = probe_losses3(w, c, x_probe, y_probe, inv, cfg)
        trace = [{"step": 0, "stage": -1, "qA": la, "qB": lb, "qC": lc}]
        prev_action = None
        rec_actions = list(rec["eval_action_sequence"])
        if len(rec_actions) != 2 * blocks:
            qb.append([rid, "action_len", len(rec_actions)])
            continue
        for stage in range(2):
            current_idx = stage + 1
            current_task = TASKS[current_idx]
            seen_tasks = TASKS[:current_idx + 1]
            previous = TASKS[:current_idx]
            for block in range(blocks):
                state = state_vec(la, lb, lc, stage, block, blocks, prev_action)
                if arm in FIXED_ACTION:
                    expected_a = int(FIXED_ACTION[arm])
                else:
                    with torch.no_grad():
                        expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
                gidx = stage * blocks + block
                if int(rec_actions[gidx]) != expected_a:
                    qb.append([rid, "action", gidx, rec_actions[gidx], expected_a])
                    break
                action = int(expected_a)
                for _ in range(upb):
                    gw, gc = task_grad(current_task)
                    if action == 1:
                        gc = np.zeros_like(gc)
                    elif action == 2:
                        gw = np.zeros_like(gw)
                    elif action == 3:
                        gw = np.zeros_like(gw)
                        gc = np.zeros_like(gc)
                    w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
                la2, lb2, lc2 = probe_losses3(w, c, x_probe, y_probe, inv, cfg)
                trace.append({"step": stage * blocks + block + 1, "stage": stage, "qA": la2, "qB": lb2, "qC": lc2})
                prev_action = action
                la, lb, lc = la2, lb2, lc2
        rec_trace = rec.get("eval_probe_trace") or []
        if len(rec_trace) != len(trace):
            qb.append([rid, "trace_len", len(rec_trace), len(trace)])
        else:
            for t1, t2 in zip(trace, rec_trace):
                td = max(abs(t1[k] - float(t2[k])) for k in ("qA", "qB", "qC"))
                maxd = max(maxd, td)
                if t1["step"] != int(t2["step"]) or t1["stage"] != int(t2["stage"]) or td > 1e-6:
                    qb.append([rid, "trace_mismatch", t1["step"], td])
                    break
        fm = final_metrics(w, c, arrays, cfg)
        d = np.load(ck, allow_pickle=False)
        ck_diff = max(float(np.max(np.abs(np.asarray(d["w"]) - w))), float(np.max(np.abs(np.asarray(d["c"]) - c))))
        maxd = max(maxd, ck_diff)
        if ck_diff > 1e-6:
            qb.append([rid, "checkpoint_replay", ck_diff])
        md = max(
            float(np.max(np.abs(np.array(fm[t]["val_nmse"]) - np.array(rec["final_by_task"][t]["val_nmse"])))) for t in TASKS
        )
        for t in TASKS:
            md = max(
                md,
                float(np.max(np.abs(np.array(fm[t]["test_nmse"]) - np.array(rec["final_by_task"][t]["test_nmse"])))),
                abs(fm[t]["val_mean"] - rec["final_by_task"][t]["val_mean"]),
                abs(fm[t]["test_mean"] - rec["final_by_task"][t]["test_mean"]),
            )
        md = max(
            md,
            abs(fm["combined_val_mean"] - rec["final_combined_val_mean"]),
            abs(fm["combined_test_mean"] - rec["final_combined_test_mean"]),
        )
        maxd = max(maxd, md)
        if md > 1e-6:
            qb.append([rid, "metrics", md])
        pass_bad = False
        for t in TASKS:
            for k in ("val_pass", "test_pass"):
                if fm[t][k] != rec["final_by_task"][t][k]:
                    pass_bad = True
        if pass_bad or fm["task_val_pass_count"] != int(rec["task_val_pass_count"]) or fm["task_test_pass_count"] != int(rec["task_test_pass_count"]):
            qb.append([rid, "pass_flags"])
        probe_bad = False
        for t, key in (("taskA", "A"), ("taskB", "B"), ("taskC", "C")):
            if abs(float(trace[0][f"q{key}"]) - rec[f"phase1_probe_{key}"]) > 1e-6 or abs(float(trace[-1][f"q{key}"]) - rec[f"final_probe_{key}"]) > 1e-6:
                probe_bad = True
        if probe_bad:
            qb.append([rid, "probe_fields"])
        if int(rec["params"]) != int(w.size + c.size) or int(rec["analytic_mac_per_example"]) != int(horizon * width * width):
            qb.append([rid, "params_mac"])
    check("checkpoint_policy_trace_and_eval_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "task_val_pass_count": int(sum(r["task_val_pass_count"] for r in rs)),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "all_tasks_pass_count": int(sum(1 for r in rs if all(r["final_by_task"][t]["test_pass"] for t in TASKS))),
            "median_final_test_mean_taskA": float(statistics.median([r["final_by_task"]["taskA"]["test_mean"] for r in rs])),
            "median_final_test_mean_taskB": float(statistics.median([r["final_by_task"]["taskB"]["test_mean"] for r in rs])),
            "median_final_test_mean_taskC": float(statistics.median([r["final_by_task"]["taskC"]["test_mean"] for r in rs])),
            "median_combined_test_mean": float(statistics.median([r["final_combined_test_mean"] for r in rs])),
            "median_combined_val_mean": float(statistics.median([r["final_combined_val_mean"] for r in rs])),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]),
            "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    ref = summary["FIXED_ALL"]
    fixed_names = ("FIXED_W_ONLY", "FIXED_C_ONLY", "FIXED_FREEZE")
    crit_records = list(recs.values())

    def per_task_pass(arm_name):
        rs_pt = [r for r in crit_records if r["arm"] == arm_name]
        return (
            int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs_pt)),
            int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs_pt)),
            int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs_pt)),
        )

    criteria, verdicts = {}, {}
    any_supported = False
    for arm in cfg["arms"]:
        a = summary[arm]
        pa = per_task_pass(arm)
        pr = per_task_pass("FIXED_ALL")
        ret = bool(
            a["median_final_test_mean_taskA"] < ref["median_final_test_mean_taskA"]
            and a["median_final_test_mean_taskB"] < ref["median_final_test_mean_taskB"]
            and pa[0] >= pr[0]
            and pa[1] >= pr[1]
        )
        acq = bool(a["median_final_test_mean_taskC"] <= ref["median_final_test_mean_taskC"] and pa[2] >= pr[2])
        comp = bool(a["all_tasks_pass_count"] >= ref["all_tasks_pass_count"] and a["median_combined_test_mean"] < ref["median_combined_test_mean"])
        criteria[arm] = {"retention_improved": ret, "acquisition_preserved": acq, "composite_improved": comp}
        if arm in RL_ARMS:
            beats = {f"beats_{fn.lower()}": bool(a["task_test_pass_count"] >= summary[fn]["task_test_pass_count"] and a["median_combined_test_mean"] < summary[fn]["median_combined_test_mean"]) for fn in ("FIXED_ALL",) + fixed_names}
            supported = bool(ret and acq and comp and all(beats.values()))
            criteria[arm].update(beats)
            criteria[arm]["arm_supported"] = supported
            verdicts[arm] = f"H06_RL_{arm}_PLASTICITY_GATING_SUPPORTED" if supported else f"H06_RL_{arm}_PLASTICITY_GATING_NOT_SUPPORTED"
            any_supported = any_supported or supported
        else:
            verdicts[arm] = "H06_PLASTICITY_FIXED_REFERENCE" if arm == "FIXED_ALL" else ("H06_PLASTICITY_FIXED_SUPPORTED" if (ret and acq) else "H06_PLASTICITY_FIXED_NOT_SUPPORTED")
    verdicts["overall"] = "H06_RL_PLASTICITY_GATING_SUPPORTED" if any_supported else "H06_RL_PLASTICITY_GATING_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 21 or ana["prior_learning_attempts"] != 2630 or ana["cumulative_learning_attempts"] != 2651:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdict={verdicts['overall']} criteria={criteria} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_rl_plasticity_gating_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 21,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
