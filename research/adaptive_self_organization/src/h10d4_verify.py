"""Independent verifier for h10_d4_rl_rule_scheduling_v1 (evaluation-episode replay, parallel)."""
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
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
OUT = ROOT / "experiments" / "h10_d4_rl_rule_scheduling_v1"
CFG = ROOT / "configs" / "h10_d4_rl_rule_scheduling_v1.json"
MAN = OUT / "h10d4_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_d4_rl_rule_scheduling_v1"))
DATASET_PATH = ARCH / "data" / "h10d4_dataset.npz"
RL_ARMS = ("REINFORCE", "A2C", "PPO")
SIGNS_NP = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=np.float64)


class PolicyNet(nn.Module):
    def __init__(self, state_dim=7, hidden=32, n_actions=3):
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


def targets_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.25 * (u * u - v * v), 0.5 * u * v, 0.25 * (u * u + v * v)])


def views_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return [raw, np.column_stack([-v, u]), np.column_stack([u, -v]), np.column_stack([v, u])]


def cka(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    return float(
        np.linalg.norm(a.T @ b, "fro") ** 2
        / max((np.linalg.norm(a.T @ a, "fro") ** 2 * np.linalg.norm(b.T @ b, "fro") ** 2) ** 0.5, 1e-300)
    )


def state_vec(q, r, alg, block, blocks, prev_action):
    onehot = np.zeros(3, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q), math.log1p(r), math.log1p(alg), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def probe_metrics(net, probe_t, y_probe, invvar, denom):
    with torch.no_grad():
        outs = [net.forward_raw(t)[0].numpy().astype(np.float64) for t in probe_t]
    q = sum(float(np.mean((outs[v] - y_probe[v]) ** 2 * invvar)) for v in range(4)) / 4.0
    r = sum(float(np.mean((outs[v] - outs[0] * SIGNS_NP[v]) ** 2 * invvar)) for v in range(1, 4)) / 3.0
    a = 0.0
    for v in range(4):
        res = outs[v][:, 0] ** 2 + outs[v][:, 1] ** 2 - outs[v][:, 2] ** 2
        a += float(np.mean(res * res) / denom) / 4.0
    return float(q), float(r), float(a)


def final_metrics(net, arrays, invvar, denom, gate):
    out = {}
    for split in ("validation", "test"):
        raw_list = arrays[f"raw_{split}_views"]
        y_list = arrays[f"y_{split}_views"]
        with torch.no_grad():
            res = [net.forward_raw(torch.tensor(raw_list[v], dtype=torch.float32)) for v in range(4)]
        outs = [res[v][0].numpy().astype(np.float64) for v in range(4)]
        nmse = []
        for v in range(4):
            nmse += [float(x) for x in np.mean((outs[v] - y_list[v]) ** 2, axis=0) * invvar]
        tag = "val" if split == "validation" else "test"
        out[f"final_{tag}_nmse"] = nmse
        out[f"final_{tag}_mean"] = float(np.mean(nmse))
        out[f"final_{tag}_pass"] = bool(np.all(np.array(nmse) <= gate))
        if split == "test":
            r = sum(float(np.mean((outs[v] - outs[0] * SIGNS_NP[v]) ** 2 * invvar)) for v in range(1, 4)) / 3.0
            a = 0.0
            for v in range(4):
                rv = outs[v][:, 0] ** 2 + outs[v][:, 1] ** 2 - outs[v][:, 2] ** 2
                a += float(np.mean(rv * rv) / denom) / 4.0
            hA = res[0][1][-1].numpy().astype(np.float64)
            ckas = [cka(hA, res[v][1][-1].numpy().astype(np.float64)) for v in range(1, 4)]
            out["equivariance_error"] = r
            out["algebraic_identity_error"] = a
            out["latent_cka"] = float(np.mean(ckas))
    return out


def build_arrays():
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    arrays = {}
    for split in ("train", "probe", "validation", "test"):
        raw = data[f"raw_{split}"]
        rv = views_np(raw)
        arrays[f"raw_{split}_views"] = rv
        arrays[f"y_{split}_views"] = [targets_np(rv[v]) for v in range(4)]
    invvar = 1.0 / arrays["y_train_views"][0].var(axis=0, ddof=0)
    denom = float(np.mean((arrays["y_train_views"][0] ** 2).sum(axis=1) ** 2))
    arrays["invvar"] = invvar
    arrays["denom"] = denom
    return arrays


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    arrays = build_arrays()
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
        policy = PolicyNet(7, int(cfg["policy_hidden"]), 3)
        policy.load_state_dict(torch.load(pp, map_location="cpu"))
        policy.eval()
        if len(rec.get("episode_returns") or []) != int(cfg["episodes"]):
            bad.append(["episode_returns_len"])
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    pred_h, tau = int(cfg["pred_hidden"]), float(cfg["ema_tau"])
    blocks, upb, batch = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"])
    lr, clip = float(cfg["learning_rate"]), float(cfg["clip"])
    invvar, denom = arrays["invvar"], arrays["denom"]
    torch.manual_seed(seed)
    net = ArcJEPA2Net(width, pred_h, horizon, tau)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(seed + 900000)
    probe_t = [torch.tensor(arrays["raw_probe_views"][v], dtype=torch.float32) for v in range(4)]
    t_signs = [torch.tensor(SIGNS_NP[v], dtype=torch.float32) for v in range(4)]
    raw_tr, y_tr = arrays["raw_train_views"], arrays["y_train_views"]
    q, r, alg = probe_metrics(net, probe_t, arrays["y_probe_views"], invvar, denom)
    trace = [{"block": 0, "q": q, "r": r, "a": alg, "J": (q + r + alg) / 3.0}]
    rec_actions = list(rec["eval_action_sequence"])
    if len(rec_actions) != blocks:
        return {"rid": rid, "bad": [["action_len"]], "maxd": maxd}
    prev_action = None
    for block in range(blocks):
        state = state_vec(q, r, alg, block, blocks, prev_action)
        if arm == "SUPERVISED":
            expected_a = 0
        elif arm == "FIXED_EQUIV":
            expected_a = 2
        else:
            with torch.no_grad():
                expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
        if int(rec_actions[block]) != expected_a:
            bad.append(["action", block, rec_actions[block], expected_a])
            break
        action = int(expected_a)
        lam = float(cfg["lambda_values"][action])
        for _ in range(upb):
            idx = rng.integers(0, len(raw_tr[0]), batch)
            opt.zero_grad()
            o0 = None
            task_sum = 0.0
            pen_sum = 0.0
            for v in range(4):
                rv = torch.tensor(raw_tr[v][idx], dtype=torch.float32)
                yv = torch.tensor(y_tr[v][idx], dtype=torch.float32)
                ov, _ = net.forward_raw(rv)
                task_sum = task_sum + ((ov - yv) ** 2).mean()
                if v == 0:
                    o0 = ov
                else:
                    pen_sum = pen_sum + ((ov - o0 * t_signs[v]) ** 2).mean()
            loss = task_sum / 4.0 + lam * (pen_sum / 3.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            net.update_target()
        q2, r2, a2 = probe_metrics(net, probe_t, arrays["y_probe_views"], invvar, denom)
        trace.append({"block": block + 1, "q": q2, "r": r2, "a": a2, "J": (q2 + r2 + a2) / 3.0})
        prev_action = action
        q, r, alg = q2, r2, a2
    rec_trace = rec.get("eval_probe_trace") or []
    if len(rec_trace) != len(trace):
        bad.append(["trace_len", len(rec_trace), len(trace)])
    else:
        for t1, t2 in zip(trace, rec_trace):
            td = max(abs(t1[k] - float(t2[k])) for k in ("q", "r", "a", "J"))
            maxd = max(maxd, td)
            if t1["block"] != int(t2["block"]) or td > 1e-6:
                bad.append(["trace", t1["block"], td])
                break
    fm = final_metrics(net, arrays, invvar, denom, float(cfg["gate"]))
    saved = torch.load(ck, map_location="cpu")
    sd = net.state_dict()
    ck_diff = max(float(torch.max(torch.abs(saved[k] - sd[k])).item()) for k in saved)
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-6:
        bad.append(["checkpoint_state", ck_diff])
    md = max(
        float(np.max(np.abs(np.array(fm["final_val_nmse"]) - np.array(rec["final_val_nmse"])))),
        float(np.max(np.abs(np.array(fm["final_test_nmse"]) - np.array(rec["final_test_nmse"])))),
        abs(fm["final_val_mean"] - rec["final_val_mean"]),
        abs(fm["final_test_mean"] - rec["final_test_mean"]),
        abs(fm["equivariance_error"] - rec["equivariance_error"]),
        abs(fm["algebraic_identity_error"] - rec["algebraic_identity_error"]),
        abs(fm["latent_cka"] - rec["latent_cka"]),
    )
    maxd = max(maxd, md)
    if md > 1e-6:
        bad.append(["metrics", md])
    joint = (fm["final_test_mean"] + fm["equivariance_error"] + fm["algebraic_identity_error"]) / 3.0
    if abs(joint - rec["joint_objective_test"]) > 1e-6:
        bad.append(["joint"])
    if fm["final_val_pass"] != rec["final_val_pass"] or fm["final_test_pass"] != rec["final_test_pass"]:
        bad.append(["pass_flags"])
    params = int(sum(p.numel() for p in net.parameters()))
    if params != int(rec["params_total"]) or int(rec["params_W"]) != int(net.W.numel()) or int(rec["params_pred"]) != int(sum(p.numel() for p in net.pred.parameters())):
        bad.append(["params"])
    if int(rec["episodes"]) != (int(cfg["episodes"]) if arm in RL_ARMS else 0):
        bad.append(["episodes"])
    if int(rec["width"]) != width or int(rec["horizon"]) != horizon or int(rec["blocks"]) != blocks or int(rec["updates_per_block"]) != upb or int(rec["updates_total"]) != blocks * upb:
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 40, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H10D4_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 15 else [["grid", len(runs)]]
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
    check("checkpoint_policy_trace_and_eval_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
            "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
            "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_final_val_mean": float(statistics.median([r["final_val_mean"] for r in rs])),
            "median_equivariance_error": float(statistics.median([r["equivariance_error"] for r in rs])),
            "median_algebraic_identity_error": float(statistics.median([r["algebraic_identity_error"] for r in rs])),
            "median_joint_objective_test": float(statistics.median([r["joint_objective_test"] for r in rs])),
            "median_latent_cka": float(statistics.median([r["latent_cka"] for r in rs])),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params_total": int(rs[0]["params_total"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    sup, fix = summary["SUPERVISED"], summary["FIXED_EQUIV"]
    criteria, verdicts = {}, {}
    any_supported = False
    for arm in RL_ARMS:
        a = summary[arm]
        q_ok = bool(a["final_test_pass_count"] >= sup["final_test_pass_count"] and a["median_final_test_mean"] <= sup["median_final_test_mean"])
        r_ok = bool(a["median_equivariance_error"] < sup["median_equivariance_error"])
        al_ok = bool(a["median_algebraic_identity_error"] < sup["median_algebraic_identity_error"])
        supported = bool(q_ok and r_ok and al_ok)
        criteria[arm] = {
            "quality_preserved": q_ok, "equivariance_improved": r_ok, "algebraic_improved": al_ok,
            "arm_supported": supported,
            "descriptive_vs_fixed_equiv": {
                "quality_preserved": bool(a["final_test_pass_count"] >= fix["final_test_pass_count"] and a["median_final_test_mean"] <= fix["median_final_test_mean"]),
                "equivariance_lower": bool(a["median_equivariance_error"] < fix["median_equivariance_error"]),
                "algebraic_lower": bool(a["median_algebraic_identity_error"] < fix["median_algebraic_identity_error"]),
            },
        }
        verdicts[arm] = f"H10_D4_{arm}_RULE_CONSISTENCY_SUPPORTED" if supported else f"H10_D4_{arm}_RULE_CONSISTENCY_NOT_SUPPORTED"
        any_supported = any_supported or supported
    verdicts["overall"] = "H10_D4_RL_RULE_CONSISTENCY_SUPPORTED" if any_supported else "H10_D4_RL_RULE_CONSISTENCY_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 15 or ana["prior_learning_attempts"] != 2303 or ana["cumulative_learning_attempts"] != 2318:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdict={verdicts['overall']} criteria={criteria} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h10_d4_rl_rule_scheduling_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
