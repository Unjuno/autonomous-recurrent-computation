"""H06/R05/H08/R07/R12 RL-adaptive rehearsal blending for three-task cumulative acquisition v1 runner (18 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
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
EXP_OUT = ROOT / "experiments" / "h06_rl_plasticity_gating_v1"
CONFIG_PATH = ROOT / "configs" / "h06_rl_plasticity_gating_v1.json"
MANIFEST_PATH = EXP_OUT / "h06pg_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_rl_plasticity_gating_v1"))
DATASET_PATH = ARCHIVE / "data" / "h06pg_dataset.npz"
VERSION = "h06_rl_plasticity_gating_v1"
TASKS = ("taskA", "taskB", "taskC")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
FIXED_ACTION = {"FIXED_ALL": 0, "FIXED_W_ONLY": 1, "FIXED_C_ONLY": 2, "FIXED_FREEZE": 3}


class ActorCritic(nn.Module):
    def __init__(self, state_dim=8, hidden=32, n_actions=3):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def logits(self, s):
        return self.actor(self.shared(s))

    def value(self, s):
        return self.critic(self.shared(s)).squeeze(-1)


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


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    p1_updates = int(cfg["phase1_updates"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]
    x_probe, y_probe = arrays["x_probe"], arrays["y_probe"]
    inv = arrays["inv"]
    w = initial_w(width, init_seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(int(rng_seed))

    def task_grad(task):
        idx = rng.integers(0, len(x_tr[task]), batch)
        loss, gw, gc = kernel_loss_grad(x_tr[task][idx], y_tr[task][idx], w, c, horizon, active, inv[task], "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        return gw, gc

    # Phase 1: fixed TaskA learning
    for _ in range(p1_updates):
        gw0, gc0 = task_grad("taskA")
        w, c = adaptive_adam(w, c, opt, gw0, gc0, lr, clip)
    la, lb, lc = probe_losses3(w, c, x_probe, y_probe, inv, cfg)
    trace = []
    transitions = []
    actions = []
    if mode == "eval":
        trace.append({"step": 0, "stage": -1, "qA": la, "qB": lb, "qC": lc})
    prev_action = None
    for stage in range(2):
        current_idx = stage + 1
        current_task = TASKS[current_idx]
        seen = TASKS[:current_idx + 1]
        previous = TASKS[:current_idx]
        for block in range(blocks):
            state = state_vec(la, lb, lc, stage, block, blocks, prev_action)
            logp = None
            if mode == "eval" and arm in FIXED_ACTION:
                action = int(FIXED_ACTION[arm])
            elif policy is None:
                raise ValueError("policy required for RL arms")
            elif mode == "meta":
                with torch.no_grad():
                    logits = policy.logits(torch.tensor(state, dtype=torch.float32))
                    dist = torch.distributions.Categorical(logits=logits)
                    a_t = dist.sample()
                    logp = float(dist.log_prob(a_t).item())
                    action = int(a_t.item())
            else:
                with torch.no_grad():
                    logits = policy.logits(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(logits).item())
            actions.append(int(action))
            j_before = (la + lb) / 2.0 if stage == 0 else (la + lb + lc) / 3.0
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
            j_after = (la2 + lb2) / 2.0 if stage == 0 else (la2 + lb2 + lc2) / 3.0
            reward = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
            if mode == "meta":
                if block < blocks - 1:
                    s_next = state_vec(la2, lb2, lc2, stage, block + 1, blocks, action)
                elif stage == 0:
                    s_next = state_vec(la2, lb2, lc2, 1, 0, blocks, action)
                else:
                    s_next = state_vec(la2, lb2, lc2, 1, blocks, blocks, action)
                transitions.append({
                    "state": state, "next_state": s_next, "action": int(action),
                    "reward": reward, "done": bool(stage == 1 and block == blocks - 1), "logp": float(logp),
                })
            else:
                trace.append({
                    "step": stage * blocks + block + 1, "stage": stage,
                    "qA": la2, "qB": lb2, "qC": lc2,
                })
            prev_action = action
            la, lb, lc = la2, lb2, lc2
    return {"w": w, "c": c, "actions": actions, "trace": trace, "transitions": transitions}


def train_meta_policy(arm, cfg, seed, arrays):
    policy = ActorCritic(9, int(cfg["policy_hidden"]), 4)
    torch.manual_seed(int(seed))
    for m in policy.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    params = list(policy.shared.parameters()) + list(policy.actor.parameters()) if arm == "REINFORCE" else list(policy.parameters())
    opt = torch.optim.Adam(params, lr=float(cfg["policy_lr"]))
    gamma, entropy_coef = float(cfg["gamma"]), float(cfg["entropy_coef"])
    episodes = int(cfg["episodes"])
    episode_returns = []
    baseline = 0.0
    ppo_buf = []
    ppo_ep_count = 0

    def update_ppo(buf):
        states = torch.tensor(np.array([t["state"] for t in buf]), dtype=torch.float32)
        actions = torch.tensor([t["action"] for t in buf], dtype=torch.long)
        old_logp = torch.tensor([t["logp"] for t in buf], dtype=torch.float32)
        returns = torch.tensor([t["return"] for t in buf], dtype=torch.float32)
        with torch.no_grad():
            v_old = policy.value(states)
        adv = returns - v_old
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(int(cfg["ppo_epochs"])):
            logits = policy.logits(states)
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(actions)
            entropy = dist.entropy().mean()
            ratio = torch.exp(logp - old_logp)
            clip = float(cfg["ppo_clip"])
            actor_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv).mean()
            values = policy.value(states)
            critic_loss = 0.5 * ((values - returns) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

    for ep in range(episodes):
        meta_seed = int(seed) + 100000 + ep * 101
        roll = run_rollout(cfg, arrays, arm, meta_seed, meta_seed + 900000, policy=policy, mode="meta")
        trans = roll["transitions"]
        rewards = [t["reward"] for t in trans]
        G = [0.0] * len(rewards)
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = rewards[t] + gamma * running
            G[t] = running
        ep_returns = float(sum(rewards))
        episode_returns.append(ep_returns)
        states = torch.tensor(np.array([t["state"] for t in trans]), dtype=torch.float32)
        actions = torch.tensor([t["action"] for t in trans], dtype=torch.long)
        logits = policy.logits(states)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        if arm == "REINFORCE":
            adv_t = torch.tensor(np.array(G) - baseline, dtype=torch.float32)
            loss = -(logp * adv_t).mean() - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            baseline = 0.9 * baseline + 0.1 * ep_returns
        elif arm == "A2C":
            next_states = torch.tensor(np.array([t["next_state"] for t in trans]), dtype=torch.float32)
            done = torch.tensor([1.0 if t["done"] else 0.0 for t in trans], dtype=torch.float32)
            rewards_t = torch.tensor(rewards, dtype=torch.float32)
            values = policy.value(states)
            with torch.no_grad():
                next_values = policy.value(next_states)
                td = rewards_t + gamma * next_values * (1.0 - done) - values
            actor_loss = -(logp * td).mean()
            critic_loss = 0.5 * ((policy.value(states) - (rewards_t + gamma * next_values * (1.0 - done))) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        else:
            ppo_ep_count += 1
            for t, ret in zip(trans, G):
                ppo_buf.append({**t, "return": float(ret)})
            if ppo_ep_count % int(cfg["ppo_episodes_per_update"]) == 0:
                update_ppo(ppo_buf)
                ppo_buf = []
    if arm == "PPO" and ppo_buf:
        update_ppo(ppo_buf)
    return policy, episode_returns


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


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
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
    seed = int(seed)
    rid = f"H06PG_{arm}_s{seed}"
    rec_path = ARCHIVE / "records" / f"{rid}.json"
    if rec_path.is_file():
        old_rec = json.loads(rec_path.read_text(encoding="utf-8"))
        old_ck = ARCHIVE / old_rec.get("model_checkpoint", "")
        if old_rec.get("status") == "ok" and old_ck.is_file() and raw_hash(old_ck) == old_rec.get("model_checkpoint_sha256"):
            return old_rec
    wall0, cpu0 = time.perf_counter(), time.process_time()
    policy = None
    episode_returns = None
    policy_rel = None
    policy_sha = None
    if arm in RL_ARMS:
        policy, episode_returns = train_meta_policy(arm, cfg, seed, arrays)
        policy.eval()
        policy_path = ARCHIVE / "checkpoints" / f"{rid}_policy.pt"
        torch.save(policy.state_dict(), policy_path)
        policy_rel = f"checkpoints/{policy_path.name}"
        policy_sha = raw_hash(policy_path)
    roll = run_rollout(cfg, arrays, arm, seed, seed + 900000, policy=policy, mode="eval")
    w, c = roll["w"], roll["c"]
    fm = final_metrics(w, c, arrays, cfg)
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
    total_updates = int(cfg["phase1_updates"]) + 2 * int(cfg["blocks_per_stage"]) * int(cfg["updates_per_block"])
    np.savez_compressed(ck, w=w, c=c, update=np.array(total_updates, dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    trace = roll["trace"]
    rec = {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]), "blocks_per_stage": int(cfg["blocks_per_stage"]),
        "updates_per_block": int(cfg["updates_per_block"]), "phase1_updates": int(cfg["phase1_updates"]),
        "updates_total": int(total_updates),
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params": int(w.size + c.size),
        "analytic_mac_per_example": int(int(cfg["horizon"]) * width * width),
        "final_by_task": {t: fm[t] for t in TASKS},
        "final_combined_val_mean": fm["combined_val_mean"],
        "final_combined_test_mean": fm["combined_test_mean"],
        "task_val_pass_count": int(fm["task_val_pass_count"]),
        "task_test_pass_count": int(fm["task_test_pass_count"]),
        "phase1_probe_A": float(trace[0]["qA"]), "phase1_probe_B": float(trace[0]["qB"]), "phase1_probe_C": float(trace[0]["qC"]),
        "final_probe_A": float(trace[-1]["qA"]), "final_probe_B": float(trace[-1]["qB"]), "final_probe_C": float(trace[-1]["qC"]),
        "eval_action_sequence": [int(a) for a in roll["actions"]],
        "eval_probe_trace": trace,
        "episode_returns": episode_returns,
        "cpu_seconds": cpu, "wall_seconds": wall,
        "model_checkpoint": f"checkpoints/{ck.name}", "model_checkpoint_sha256": raw_hash(ck),
        "policy_checkpoint": policy_rel, "policy_checkpoint_sha256": policy_sha,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    return rec


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in man["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / man["dataset"]["path"]
    if raw_hash(ds) != man["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    tasks = [(arm, int(seed)) for arm in cfg["arms"] for seed in cfg["model_seeds"]]
    total = len(tasks)
    results = {}
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            results[rec["run_id"]] = rec
            passes = "".join("1" if rec["final_by_task"][t]["test_pass"] else "0" for t in TASKS)
            print(
                f"[{len(results)}/{total}] {rec['run_id']} passABC={passes} combined_test={rec['final_combined_test_mean']:.4e} "
                f"actions={rec['eval_action_sequence']} cpu={rec['cpu_seconds']:.2f}s",
                flush=True,
            )
    records = [results[f"H06PG_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = [
        "run_id", "arm", "seed", "task_val_pass_count", "task_test_pass_count",
        "combined_val_mean", "combined_test_mean", "taskA_val_mean", "taskB_val_mean", "taskC_val_mean",
        "taskA_test_mean", "taskB_test_mean", "taskC_test_mean", "phase1_probe_A", "final_probe_A",
        "eval_action_sequence", "params", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256",
        "policy_checkpoint", "policy_checkpoint_sha256",
    ]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_val_pass_count": r["task_val_pass_count"], "task_test_pass_count": r["task_test_pass_count"],
                "combined_val_mean": r["final_combined_val_mean"], "combined_test_mean": r["final_combined_test_mean"],
                "taskA_val_mean": r["final_by_task"]["taskA"]["val_mean"], "taskB_val_mean": r["final_by_task"]["taskB"]["val_mean"],
                "taskC_val_mean": r["final_by_task"]["taskC"]["val_mean"], "taskA_test_mean": r["final_by_task"]["taskA"]["test_mean"],
                "taskB_test_mean": r["final_by_task"]["taskB"]["test_mean"], "taskC_test_mean": r["final_by_task"]["taskC"]["test_mean"],
                "phase1_probe_A": r["phase1_probe_A"], "final_probe_A": r["final_probe_A"],
                "eval_action_sequence": ",".join(str(x) for x in r["eval_action_sequence"]),
                "params": r["params"], "cpu_seconds": r["cpu_seconds"],
                "model_checkpoint": r["model_checkpoint"], "model_checkpoint_sha256": r["model_checkpoint_sha256"],
                "policy_checkpoint": r["policy_checkpoint"] or "", "policy_checkpoint_sha256": r["policy_checkpoint_sha256"] or "",
            })
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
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
    crit_records = records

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
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_rl_plasticity_gating",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 21, "prior_learning_attempts": 2630,
        "cumulative_learning_attempts": 2651, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params, Phase1 2500 updates + Stage2/Stage3 10 blocksx200 each total6500, three fixed action modes and RL policies,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP and behavioral NMSE retention only; verifier replays evaluation episodes from saved policy/model checkpoints but does not re-run meta-training trajectories; no circuit-level ablation/equivalence or cumulative-capability proof, unknown primitive discovery, build/transport/contention economics, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
