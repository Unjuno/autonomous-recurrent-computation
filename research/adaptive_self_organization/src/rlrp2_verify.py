"""Independent verifier for rl_reward_provision_v2."""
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
OUT = ROOT / "experiments" / "rl_reward_provision_v2"
CFG = ROOT / "configs" / "rl_reward_provision_v2.json"
MAN = OUT / "rlrp2_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_rl_reward_provision_v2"))
N_TEACHERS = 3
ACTIONS = [(t0, t1, t2) for t0 in range(6) for t1 in range(6) for t2 in range(6) if len({t0, t1, t2}) == 3]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}


class PolicyNet(nn.Module):
    def __init__(self, state_dim=19, hidden=32, n_actions=120):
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


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adam_step(w, c, opt, gw, gc, lr, clip=1.0):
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


def cost_matrix(pred, y, inv):
    diff = pred[:, None, :] - y[:, :, None]
    return np.mean(diff * diff, axis=0) * inv[:, None]


def assignment_score(cost, action):
    return float(np.mean([cost[k, action[k]] for k in range(N_TEACHERS)]))


def best_assignment(cost):
    return int(np.argmin([assignment_score(cost, a) for a in ACTIONS]))


def state_vec(cost, block, blocks):
    return np.concatenate([np.log1p(cost).reshape(-1), np.array([block / max(blocks - 1, 1)], dtype=np.float64)])


def calibrate(w, c, data, inv, cfg):
    width, horizon, gate = int(cfg["width"]), int(cfg["horizon"]), float(cfg["gate"])
    cv = cost_matrix(kernel_forward(embed(data["raw_validation"], width), w, c, horizon, "A2"), data["targets_validation"], inv)
    ct = cost_matrix(kernel_forward(embed(data["raw_test"], width), w, c, horizon, "A2"), data["targets_test"], inv)
    a = best_assignment(cv)
    times = list(ACTIONS[a])
    vv = [float(cv[k, times[k]]) for k in range(N_TEACHERS)]
    tt = [float(ct[k, times[k]]) for k in range(N_TEACHERS)]
    return a, [int(x) for x in times], vv, tt, bool(np.all(np.array(vv) <= gate)), bool(np.all(np.array(tt) <= gate))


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
    ab = [r["relative_path"] for r in arch if not (ARCH / r["relative_path"]).is_file() or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCH / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 40, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    x_tr = embed(data["raw_train"], width)
    y_tr = data["targets_train"]
    x_probe = embed(data["raw_probe"], width)
    y_probe = data["targets_probe"]
    inv = 1.0 / y_tr.var(axis=0, ddof=0)
    expected = {f"RLRP2_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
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
            gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    qb = []
    maxd = 0.0
    blocks, upb, batch, lr, clip = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    fixed_idx = ACTION_TO_IDX[tuple(int(v) for v in cfg["fixed_times"])]
    for rid, rec in recs.items():
        arm = rec["arm"]
        ck = ARCH / rec["model_checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["model_checkpoint_sha256"]:
            qb.append([rid, "model_hash"])
            continue
        policy = None
        if arm in ("REINFORCE", "A2C", "PPO"):
            pp = ARCH / rec["policy_checkpoint"]
            if not pp.is_file() or raw_hash(pp) != rec["policy_checkpoint_sha256"]:
                qb.append([rid, "policy_hash"])
                continue
            policy = PolicyNet(int(cfg["n_teachers"]) * int(cfg["horizon"]) + 1, int(cfg["policy_hidden"]), len(ACTIONS))
            policy.load_state_dict(torch.load(pp, map_location="cpu"))
            policy.eval()
        seed = int(rec["seed"])
        w = initial_w(width, seed)
        c = np.zeros((width, 8), dtype=np.float64)
        opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
        rng = np.random.default_rng(seed + 900000)
        recorded_actions = list(rec["eval_action_sequence"])
        if len(recorded_actions) != blocks:
            qb.append([rid, "action_len", len(recorded_actions)])
            continue
        probe_scores = []
        for block in range(blocks):
            cb = cost_matrix(kernel_forward(x_probe, w, c, horizon, "A2"), y_probe, inv)
            if arm == "FIXED_TIMES":
                expected_a = fixed_idx
            elif arm == "GREEDY_PROBE":
                expected_a = best_assignment(cb)
            else:
                with torch.no_grad():
                    expected_a = int(torch.argmax(policy.logits(torch.tensor(state_vec(cb, block, blocks), dtype=torch.float32))).item())
            if int(recorded_actions[block]) != expected_a:
                qb.append([rid, "action", block, recorded_actions[block], expected_a])
                break
            times = ACTIONS[int(recorded_actions[block])]
            for _ in range(upb):
                idx = rng.integers(0, len(x_tr), batch)
                loss, gw, gc = kernel_loss_grad(x_tr[idx], y_tr[idx], w, c, horizon, times, inv, "A2", compute_grad_c=True)
                w, c = adam_step(w, c, opt, gw, gc, lr, clip)
            ca = cost_matrix(kernel_forward(x_probe, w, c, horizon, "A2"), y_probe, inv)
            probe_scores.append(float(np.mean(np.min(ca, axis=1))))
        d = np.load(ck, allow_pickle=False)
        dw = float(np.max(np.abs(np.asarray(d["w"]) - w)))
        dc = float(np.max(np.abs(np.asarray(d["c"]) - c)))
        maxd = max(maxd, dw, dc)
        if max(dw, dc) > 1e-10:
            qb.append([rid, "checkpoint_replay", dw, dc])
        a, times, vv, tt, vp, tp = calibrate(w, c, data, inv, cfg)
        md = max(abs(float(np.mean(vv)) - rec["final_val_mean"]), abs(float(np.mean(tt)) - rec["final_test_mean"]), abs(vv[0] - rec["final_val_nmse_selected"][0]), abs(vv[1] - rec["final_val_nmse_selected"][1]), abs(tt[0] - rec["final_test_nmse_selected"][0]), abs(tt[1] - rec["final_test_nmse_selected"][1]))
        maxd = max(maxd, md)
        if md > 1e-10 or a != rec["selected_action"] or times != rec["selected_times"] or vp != rec["final_val_pass"] or tp != rec["final_test_pass"]:
            qb.append([rid, "metrics", md])
        if arm in ("REINFORCE", "A2C", "PPO") and len(rec.get("policy_episode_returns") or []) != int(cfg["episodes"]):
            qb.append([rid, "policy_returns_len"])
    check("checkpoint_policy_and_eval_trajectory_replay", len(qb) == 0 and maxd <= 1e-10, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
            "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
            "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_final_val_mean": float(statistics.median([r["final_val_mean"] for r in rs])),
            "selected_times_by_seed": {str(r["seed"]): r["selected_times"] for r in rs},
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    fx, gr = summary["FIXED_TIMES"], summary["GREEDY_PROBE"]
    criteria = {}
    verdicts = {}
    any_supported = False
    for arm in ("REINFORCE", "A2C", "PPO"):
        a = summary[arm]
        bf = bool(a["median_final_test_mean"] < fx["median_final_test_mean"] and a["final_test_pass_count"] >= fx["final_test_pass_count"])
        bg = bool(a["median_final_test_mean"] < gr["median_final_test_mean"] and a["final_test_pass_count"] >= gr["final_test_pass_count"])
        criteria[arm] = {"beats_fixed": bf, "beats_greedy": bg, "arm_supported": bool(bf and bg)}
        verdicts[arm] = f"RL_{arm}_REWARD_OPT_SUPPORTED" if (bf and bg) else f"RL_{arm}_REWARD_OPT_NOT_SUPPORTED"
        any_supported = any_supported or (bf and bg)
    verdicts["overall"] = "RL_REWARD_PROVISION_V2_SUPPORTED" if any_supported else "RL_REWARD_PROVISION_V2_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 15 or ana["prior_learning_attempts"] != 2030 or ana["cumulative_learning_attempts"] != 2045:
        vb.append("ledger")
    check("analysis_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "rl_reward_provision_v2", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
