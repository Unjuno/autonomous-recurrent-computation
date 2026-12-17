"""Independent verifier for h08_rl_basis_transfer_v5."""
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
OUT = ROOT / "experiments" / "h08_rl_basis_transfer_v5"
CFG = ROOT / "configs" / "h08_rl_basis_transfer_v5.json"
MAN = OUT / "h08rl_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_transfer_v5"))
PRE = ("P_task1", "P_task2")
ALL_TASKS = ("P_task1", "P_task2", "P_task3")


class PolicyNet(nn.Module):
    def __init__(self, state_dim=6, hidden=32, n_actions=3):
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


def nmse_outputs(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def probe_losses(w, c, x_probe, y_probe, inv, cfg):
    horizon, active = int(cfg["horizon"]), tuple(int(v) for v in cfg["active_times"])
    out = []
    for tid, task in enumerate(PRE):
        nm = nmse_outputs(kernel_forward(x_probe[tid], w, c, horizon, "A2"), y_probe[task], inv[task], active)
        out.append(float(np.mean(nm)))
    return out[0], out[1]


def state_vec(la, lb, block, blocks, prev_action):
    onehot = np.zeros(3, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([np.array([math.log1p(la), math.log1p(lb), block / max(blocks - 1, 1)], dtype=np.float64), onehot])


def task_eval(w, c, raw_val, raw_test, y_val, y_test, inv, cfg, task_id):
    width, horizon, active, gate = int(cfg["width"]), int(cfg["horizon"]), tuple(int(v) for v in cfg["active_times"]), float(cfg["gate"])
    vv = [float(v) for v in nmse_outputs(kernel_forward(embed(raw_val, width, task_id), w, c, horizon, "A2"), y_val, inv, active)]
    tt = [float(v) for v in nmse_outputs(kernel_forward(embed(raw_test, width, task_id), w, c, horizon, "A2"), y_test, inv, active)]
    return {"val_nmse": vv, "test_nmse": tt, "val_mean": float(np.mean(vv)), "test_mean": float(np.mean(tt)), "val_pass": bool(np.all(np.array(vv) <= gate)), "test_pass": bool(np.all(np.array(tt) <= gate))}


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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 46, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    x_tr = {task: embed(data["raw_train"], width, tid) for tid, task in enumerate(ALL_TASKS)}
    y_tr = {task: data[f"{task}_train"] for task in ALL_TASKS}
    x_probe = [embed(data["raw_probe"], width, tid) for tid in range(2)]
    y_probe = {task: data[f"{task}_probe"] for task in PRE}
    inv = {task: 1.0 / y_tr[task].var(axis=0, ddof=0) for task in ALL_TASKS}
    blocks, upb, batch, lr, clip = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    expected = {f"H08RL_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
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
            gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    qb = []
    maxd = 0.0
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
            policy = PolicyNet(6, int(cfg["policy_hidden"]), 3)
            policy.load_state_dict(torch.load(pp, map_location="cpu"))
            policy.eval()
        seed = int(rec["seed"])
        w = initial_w(width, seed)
        c = np.zeros((width, 8), dtype=np.float64)
        if arm == "SCRATCH":
            opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
            rng = np.random.default_rng(seed + 820000)
            for _ in range(int(cfg["updates_scratch"])):
                idx = rng.integers(0, len(x_tr["P_task3"]), batch)
                _, gw, gc = kernel_loss_grad(x_tr["P_task3"][idx], y_tr["P_task3"][idx], w, c, horizon, active, inv["P_task3"], "A2", compute_grad_c=True)
                w, c = adam_step(w, c, opt, gw, gc, lr, clip)
        else:
            opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
            rng = np.random.default_rng(seed + 900000)
            rec_actions = list(rec["pretrain_actions"])
            if len(rec_actions) != blocks:
                qb.append([rid, "action_len", len(rec_actions)])
                continue
            prev_action = None
            for block in range(blocks):
                la, lb = probe_losses(w, c, x_probe, y_probe, inv, cfg)
                if arm == "JOINT":
                    expected_a = 2
                elif arm == "ALTERNATE":
                    expected_a = 0 if block % 2 == 0 else 1
                else:
                    s = state_vec(la, lb, block, blocks, prev_action)
                    with torch.no_grad():
                        expected_a = int(torch.argmax(policy.logits(torch.tensor(s, dtype=torch.float32))).item())
                if int(rec_actions[block]) != expected_a:
                    qb.append([rid, "action", block, rec_actions[block], expected_a])
                    break
                a = int(rec_actions[block])
                for _ in range(upb):
                    if a == 0:
                        idx = rng.integers(0, len(x_tr["P_task1"]), batch)
                        _, gw, gc = kernel_loss_grad(x_tr["P_task1"][idx], y_tr["P_task1"][idx], w, c, horizon, active, inv["P_task1"], "A2", compute_grad_c=True)
                    elif a == 1:
                        idx = rng.integers(0, len(x_tr["P_task2"]), batch)
                        _, gw, gc = kernel_loss_grad(x_tr["P_task2"][idx], y_tr["P_task2"][idx], w, c, horizon, active, inv["P_task2"], "A2", compute_grad_c=True)
                    else:
                        idxa = rng.integers(0, len(x_tr["P_task1"]), batch)
                        idxb = rng.integers(0, len(x_tr["P_task2"]), batch)
                        _, gwa, gca = kernel_loss_grad(x_tr["P_task1"][idxa], y_tr["P_task1"][idxa], w, c, horizon, active, inv["P_task1"], "A2", compute_grad_c=True)
                        _, gwb, gcb = kernel_loss_grad(x_tr["P_task2"][idxb], y_tr["P_task2"][idxb], w, c, horizon, active, inv["P_task2"], "A2", compute_grad_c=True)
                        gw = 0.5 * (gwa + gwb)
                        gc = 0.5 * (gca + gcb)
                    w, c = adam_step(w, c, opt, gw, gc, lr, clip)
                prev_action = a
            opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
            rng = np.random.default_rng(seed + 820000)
            for _ in range(int(cfg["updates_finetune"])):
                idx = rng.integers(0, len(x_tr["P_task3"]), batch)
                _, gw, gc = kernel_loss_grad(x_tr["P_task3"][idx], y_tr["P_task3"][idx], w, c, horizon, active, inv["P_task3"], "A2", compute_grad_c=True)
                w, c = adam_step(w, c, opt, gw, gc, lr, clip)
        d = np.load(ck, allow_pickle=False)
        dw = float(np.max(np.abs(np.asarray(d["w"]) - w)))
        dc = float(np.max(np.abs(np.asarray(d["c"]) - c)))
        maxd = max(maxd, dw, dc)
        if max(dw, dc) > 1e-10:
            qb.append([rid, "checkpoint_replay", dw, dc])
        f3 = task_eval(w, c, data["raw_validation"], data["raw_test"], data["P_task3_validation"], data["P_task3_test"], inv["P_task3"], cfg, 2)
        md = max(abs(f3["val_mean"] - rec["final_val_mean"]), abs(f3["test_mean"] - rec["final_test_mean"]), abs(f3["test_mean"] - rec["final_task3"]["test_mean"]), abs(f3["val_mean"] - rec["final_task3"]["val_mean"]))
        maxd = max(maxd, md)
        if md > 1e-10 or f3["val_pass"] != rec["final_val_pass"] or f3["test_pass"] != rec["final_test_pass"]:
            qb.append([rid, "final_metrics", md])
        for tid, task in enumerate(PRE):
            re = task_eval(w, c, data["raw_validation"], data["raw_test"], data[f"{task}_validation"], data[f"{task}_test"], inv[task], cfg, tid)
            rr = rec["retention"][task]
            md2 = max(abs(re["val_mean"] - rr["val_mean"]), abs(re["test_mean"] - rr["test_mean"]))
            maxd = max(maxd, md2)
            if md2 > 1e-10 or re["val_pass"] != rr["val_pass"] or re["test_pass"] != rr["test_pass"]:
                qb.append([rid, "retention", task, md2])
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
            "median_retention_task1_test_mean": float(statistics.median([r["retention"]["P_task1"]["test_mean"] for r in rs])),
            "median_retention_task2_test_mean": float(statistics.median([r["retention"]["P_task2"]["test_mean"] for r in rs])),
            "pretrain_actions_by_seed": {str(r["seed"]): r["pretrain_actions"] for r in rs},
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    jt, alt = summary["JOINT"], summary["ALTERNATE"]
    criteria = {}
    verdicts = {}
    any_supported = False
    for arm in ("REINFORCE", "A2C", "PPO"):
        a = summary[arm]
        bj = bool(a["final_test_pass_count"] >= jt["final_test_pass_count"] and a["median_final_test_mean"] < jt["median_final_test_mean"])
        ba = bool(a["final_test_pass_count"] >= alt["final_test_pass_count"] and a["median_final_test_mean"] < alt["median_final_test_mean"])
        criteria[arm] = {"beats_joint": bj, "beats_alternate": ba, "arm_supported": bool(bj and ba)}
        verdicts[arm] = f"H08_RL_{arm}_TRANSFER_SUPPORTED" if (bj and ba) else f"H08_RL_{arm}_TRANSFER_NOT_SUPPORTED"
        any_supported = any_supported or (bj and ba)
    verdicts["overall"] = "H08_RL_BASIS_TRANSFER_SUPPORTED" if any_supported else "H08_RL_BASIS_TRANSFER_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 18 or ana["prior_learning_attempts"] != 2060 or ana["cumulative_learning_attempts"] != 2078:
        vb.append("ledger")
    check("analysis_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h08_rl_basis_transfer_v5", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 18,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
