"""Independent verifier for h10_rl_rotation_rule_v6."""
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
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
OUT = ROOT / "experiments" / "h10_rl_rotation_rule_v6"
CFG = ROOT / "configs" / "h10_rl_rotation_rule_v6.json"
MAN = OUT / "h10rl_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_rl_rotation_rule_v6"))
RL_ARMS = ("REINFORCE", "A2C", "PPO")


class PolicyNet(nn.Module):
    def __init__(self, state_dim=7, hidden=32, n_actions=3):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def logits(self, s):
        return self.actor(self.shared(s))


T_SIGN_NP = np.array([-1.0, -1.0, 1.0], dtype=np.float64)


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


def rotate_raw(raw):
    return np.column_stack([-raw[:, 1], raw[:, 0]])


def transform_targets(y):
    return np.column_stack([-y[:, 0], -y[:, 1], y[:, 2]])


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


def probe_metrics(net, probe_a_t, probe_b_t, y_probe_a, y_probe_b, invvar, denom):
    with torch.no_grad():
        oa, _ = net.forward_raw(probe_a_t)
        ob, _ = net.forward_raw(probe_b_t)
    oa_n = oa.numpy().astype(np.float64)
    ob_n = ob.numpy().astype(np.float64)
    q = 0.5 * (
        float(np.mean((oa_n - y_probe_a) ** 2 * invvar))
        + float(np.mean((ob_n - y_probe_b) ** 2 * invvar))
    )
    r = float(np.mean((ob_n - oa_n * T_SIGN_NP) ** 2 * invvar))
    rA = oa_n[:, 0] ** 2 + oa_n[:, 1] ** 2 - oa_n[:, 2] ** 2
    rB = ob_n[:, 0] ** 2 + ob_n[:, 1] ** 2 - ob_n[:, 2] ** 2
    alg = float(np.mean((rA * rA + rB * rB) / 2.0) / denom)
    return float(q), float(r), float(alg)


def final_metrics(net, arrays, invvar, denom, gate):
    out = {}
    for split in ("validation", "test"):
        ra = torch.tensor(arrays[f"raw_{split}"], dtype=torch.float32)
        rb = torch.tensor(arrays[f"raw_{split}_b"], dtype=torch.float32)
        with torch.no_grad():
            oa, sa = net.forward_raw(ra)
            ob, sb = net.forward_raw(rb)
        oa_n = oa.numpy().astype(np.float64)
        ob_n = ob.numpy().astype(np.float64)
        ya = arrays[f"y_{split}"]
        yb = arrays[f"y_{split}_b"]
        nm = [float(v) for v in np.mean((oa_n - ya) ** 2, axis=0) * invvar]
        nm += [float(v) for v in np.mean((ob_n - yb) ** 2, axis=0) * invvar]
        tag = "val" if split == "validation" else "test"
        out[f"final_{tag}_nmse"] = nm
        out[f"final_{tag}_mean"] = float(np.mean(nm))
        out[f"final_{tag}_pass"] = bool(np.all(np.array(nm) <= gate))
        if split == "test":
            rot_expected = oa_n * T_SIGN_NP
            out["rotation_equivariance_error"] = float(np.mean((ob_n - rot_expected) ** 2 * invvar))
            rA = oa_n[:, 0] ** 2 + oa_n[:, 1] ** 2 - oa_n[:, 2] ** 2
            rB = ob_n[:, 0] ** 2 + ob_n[:, 1] ** 2 - ob_n[:, 2] ** 2
            out["algebraic_identity_error"] = float(np.mean((rA * rA + rB * rB) / 2.0) / denom)
            out["latent_cka"] = cka(sa[-1].numpy().astype(np.float64), sb[-1].numpy().astype(np.float64))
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 40, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    arrays = {}
    for split in ("train", "probe", "validation", "test"):
        raw = data[f"raw_{split}"]
        arrays[f"raw_{split}"] = raw
        arrays[f"raw_{split}_b"] = rotate_raw(raw)
        arrays[f"y_{split}"] = targets_np(raw)
        arrays[f"y_{split}_b"] = transform_targets(arrays[f"y_{split}"])
    invvar = 1.0 / arrays["y_train"].var(axis=0, ddof=0)
    denom = float(np.mean((arrays["y_train"] ** 2).sum(axis=1) ** 2))
    expected = {f"H10RLROT_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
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

    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    pred_h, tau = int(cfg["pred_hidden"]), float(cfg["ema_tau"])
    blocks, upb, batch = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"])
    lr, clip, gate = float(cfg["learning_rate"]), float(cfg["clip"]), float(cfg["gate"])
    qb = []
    maxd = 0.0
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
            policy = PolicyNet(7, int(cfg["policy_hidden"]), 3)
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
        if int(rec["width"]) != width or int(rec["horizon"]) != horizon or int(rec["blocks"]) != blocks or int(rec["updates_per_block"]) != upb or int(rec["updates_total"]) != blocks * upb:
            qb.append([rid, "config_fields"])
        torch.manual_seed(seed)
        net = ArcJEPA2Net(width, pred_h, horizon, tau)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        rng = np.random.default_rng(seed + 900000)
        probe_a_t = torch.tensor(arrays["raw_probe"], dtype=torch.float32)
        probe_b_t = torch.tensor(arrays["raw_probe_b"], dtype=torch.float32)
        raw_train, raw_train_b = arrays["raw_train"], arrays["raw_train_b"]
        y_train, y_train_b = arrays["y_train"], arrays["y_train_b"]
        q, r, alg = probe_metrics(net, probe_a_t, probe_b_t, arrays["y_probe"], arrays["y_probe_b"], invvar, denom)
        trace = [{"block": 0, "q": q, "r": r, "a": alg, "J": (q + r + alg) / 3.0}]
        prev_action = None
        rec_actions = list(rec["eval_action_sequence"])
        if len(rec_actions) != blocks:
            qb.append([rid, "action_len", len(rec_actions)])
            continue
        t_sign_t = torch.tensor(T_SIGN_NP, dtype=torch.float32)
        for block in range(blocks):
            state = state_vec(q, r, alg, block, blocks, prev_action)
            if arm == "SUPERVISED":
                expected_a = 0
            elif arm == "ROT_EQUIV":
                expected_a = 2
            else:
                with torch.no_grad():
                    expected_a = int(torch.argmax(policy.logits(torch.tensor(state, dtype=torch.float32))).item())
            if int(rec_actions[block]) != expected_a:
                qb.append([rid, "action", block, rec_actions[block], expected_a])
                break
            action = int(expected_a)
            lam = float(cfg["lambda_values"][action])
            for _ in range(upb):
                idx = rng.integers(0, len(raw_train), batch)
                ra = torch.tensor(raw_train[idx], dtype=torch.float32)
                rb = torch.tensor(raw_train_b[idx], dtype=torch.float32)
                ya = torch.tensor(y_train[idx], dtype=torch.float32)
                yb = torch.tensor(y_train_b[idx], dtype=torch.float32)
                opt.zero_grad()
                oa, sa = net.forward_raw(ra)
                ob, sb = net.forward_raw(rb)
                task = (((oa - ya) ** 2) + ((ob - yb) ** 2)).mean()
                if lam > 0.0:
                    loss = task + lam * ((ob - oa * t_sign_t) ** 2).mean()
                else:
                    loss = task
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step()
                net.update_target()
            q2, r2, a2 = probe_metrics(net, probe_a_t, probe_b_t, arrays["y_probe"], arrays["y_probe_b"], invvar, denom)
            trace.append({"block": block + 1, "q": q2, "r": r2, "a": a2, "J": (q2 + r2 + a2) / 3.0})
            prev_action = action
            q, r, alg = q2, r2, a2
        rec_trace = rec.get("eval_probe_trace") or []
        if len(rec_trace) != len(trace):
            qb.append([rid, "trace_len", len(rec_trace), len(trace)])
        else:
            for t1, t2 in zip(trace, rec_trace):
                td = max(abs(t1[k] - float(t2[k])) for k in ("q", "r", "a", "J"))
                maxd = max(maxd, td)
                if t1["block"] != int(t2["block"]) or td > 1e-6:
                    qb.append([rid, "trace_mismatch", t1["block"], td])
                    break
        fm = final_metrics(net, arrays, invvar, denom, gate)
        saved = torch.load(ck, map_location="cpu")
        sd = net.state_dict()
        ck_diff = max(float(torch.max(torch.abs(saved[k] - sd[k])).item()) for k in saved)
        maxd = max(maxd, ck_diff)
        if ck_diff > 1e-6:
            qb.append([rid, "checkpoint_replay", ck_diff])
        md = max(
            float(np.max(np.abs(fm["final_val_nmse"] - np.array(rec["final_val_nmse"])))),
            float(np.max(np.abs(fm["final_test_nmse"] - np.array(rec["final_test_nmse"])))),
            abs(fm["final_val_mean"] - rec["final_val_mean"]),
            abs(fm["final_test_mean"] - rec["final_test_mean"]),
            abs(fm["rotation_equivariance_error"] - rec["rotation_equivariance_error"]),
            abs(fm["algebraic_identity_error"] - rec["algebraic_identity_error"]),
            abs(fm["latent_cka"] - rec["latent_cka"]),
        )
        maxd = max(maxd, md)
        joint = (fm["final_test_mean"] + fm["rotation_equivariance_error"] + fm["algebraic_identity_error"]) / 3.0
        if abs(joint - rec["joint_objective_test"]) > 1e-6:
            qb.append([rid, "joint_objective", joint, rec["joint_objective_test"]])
        if md > 1e-6 or fm["final_val_pass"] != rec["final_val_pass"] or fm["final_test_pass"] != rec["final_test_pass"]:
            qb.append([rid, "metrics_or_gate", md])
        params = int(sum(p.numel() for p in net.parameters()))
        if params != int(rec["params_total"]) or int(rec["params_W"]) != int(net.W.numel()) or int(rec["params_pred"]) != int(sum(p.numel() for p in net.pred.parameters())):
            qb.append([rid, "params"])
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
            "median_rotation_equivariance_error": float(statistics.median([r["rotation_equivariance_error"] for r in rs])),
            "median_algebraic_identity_error": float(statistics.median([r["algebraic_identity_error"] for r in rs])),
            "median_joint_objective_test": float(statistics.median([r["joint_objective_test"] for r in rs])),
            "median_latent_cka": float(statistics.median([r["latent_cka"] for r in rs])),
            "eval_action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params_total": int(rs[0]["params_total"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    sup, rot = summary["SUPERVISED"], summary["ROT_EQUIV"]
    criteria, verdicts = {}, {}
    any_supported = False
    for arm in RL_ARMS:
        a = summary[arm]
        q_ok = bool(a["final_test_pass_count"] >= sup["final_test_pass_count"] and a["median_final_test_mean"] <= sup["median_final_test_mean"])
        r_ok = bool(a["median_rotation_equivariance_error"] < sup["median_rotation_equivariance_error"])
        al_ok = bool(a["median_algebraic_identity_error"] < sup["median_algebraic_identity_error"])
        supported = bool(q_ok and r_ok and al_ok)
        criteria[arm] = {
            "quality_preserved": q_ok, "rotation_improved": r_ok, "algebraic_improved": al_ok,
            "arm_supported": supported,
            "descriptive_vs_fixed_rot_equiv": {
                "quality_preserved": bool(a["final_test_pass_count"] >= rot["final_test_pass_count"] and a["median_final_test_mean"] <= rot["median_final_test_mean"]),
                "rotation_lower": bool(a["median_rotation_equivariance_error"] < rot["median_rotation_equivariance_error"]),
                "algebraic_lower": bool(a["median_algebraic_identity_error"] < rot["median_algebraic_identity_error"]),
            },
        }
        verdicts[arm] = f"H10_RL_{arm}_ROTATION_RULE_CONSISTENCY_SUPPORTED" if supported else f"H10_RL_{arm}_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED"
        any_supported = any_supported or supported
    verdicts["overall"] = "H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED" if any_supported else "H10_RL_ROTATION_RULE_CONSISTENCY_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 15 or ana["prior_learning_attempts"] != 2228 or ana["cumulative_learning_attempts"] != 2243:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdict={verdicts['overall']} criteria={criteria} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h10_rl_rotation_rule_v6", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
