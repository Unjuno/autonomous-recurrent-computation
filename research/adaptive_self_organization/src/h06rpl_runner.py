"""H06/R05/H08/R07/R12 RL-adaptive experience-replay scheduling v1 runner (18 fresh runs)."""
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
EXP_OUT = ROOT / "experiments" / "h06_rl_replay_scheduling_v1"
CONFIG_PATH = ROOT / "configs" / "h06_rl_replay_scheduling_v1.json"
MANIFEST_PATH = EXP_OUT / "h06rpl_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_rl_replay_scheduling_v1"))
DATASET_PATH = ARCHIVE / "data" / "h06rpl_dataset.npz"
VERSION = "h06_rl_replay_scheduling_v1"
TASKS = ("taskA", "taskB", "taskC")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
FIXED_REPLAY = {"NO_REPLAY": 0, "FIXED_ONE": 1, "FIXED_THREE": 3}
HIDDEN = list(range(12))


class ActorCritic(nn.Module):
    def __init__(self, state_dim=10, hidden=32, n_actions=4):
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


def state_vec(q1, q2, q3, stage, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q1), math.log1p(q2), math.log1p(q3), float(stage), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    inv = arrays["inv"]
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]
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

    for _ in range(int(cfg["stage_updates"])):
        gw, gc = task_grad("taskA")
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    q1, q2, q3 = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    trace = []
    if mode == "eval":
        trace.append({"step": 0, "stage": -1, "q1": q1, "q2": q2, "q3": q3})
    transitions, actions = [], []
    prev_action = None
    for stage in range(2):
        old = TASKS[:stage + 1]
        current = TASKS[stage + 1]
        for block in range(blocks):
            state = state_vec(q1, q2, q3, stage, block, blocks, prev_action)
            logp = None
            if mode == "eval" and arm in FIXED_REPLAY:
                action = int(FIXED_REPLAY[arm])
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
            j_before = (q1 + q2) / 2.0 if stage == 0 else (q1 + q2 + q3) / 3.0
            for _ in range(upb):
                gw, gc = task_grad(current)
                for i in range(int(action)):
                    old_task = old[i % len(old)]
                    grw, grc = task_grad(old_task)
                    gw = gw + grw
                    gc = gc + grc
                denom = 1 + int(action)
                w, c = adaptive_adam(w, c, opt, gw / denom, gc / denom, lr, clip)
            q1b, q2b, q3b = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
            j_after = (q1b + q2b) / 2.0 if stage == 0 else (q1b + q2b + q3b) / 3.0
            reward = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
            if mode == "meta":
                if block < blocks - 1:
                    s_next = state_vec(q1b, q2b, q3b, stage, block + 1, blocks, action)
                elif stage == 0:
                    s_next = state_vec(q1b, q2b, q3b, 1, 0, blocks, action)
                else:
                    s_next = state_vec(q1b, q2b, q3b, 1, blocks, blocks, action)
                transitions.append({
                    "state": state, "next_state": s_next, "action": int(action),
                    "reward": reward, "done": bool(stage == 1 and block == blocks - 1), "logp": float(logp),
                })
            else:
                trace.append({"step": stage * blocks + block + 1, "stage": stage, "q1": q1b, "q2": q2b, "q3": q3b})
            prev_action = action
            q1, q2, q3 = q1b, q2b, q3b
    return {"w": w, "c": c, "actions": actions, "trace": trace, "transitions": transitions}


def train_meta_policy(arm, cfg, seed, arrays):
    policy = ActorCritic(10, int(cfg["policy_hidden"]), 4)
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


def diagnostics(w, c, arrays, inv, cfg):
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


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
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
    seed = int(seed)
    rid = f"H06RPL_{arm}_s{seed}"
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
    diag = diagnostics(w, c, arrays, arrays["inv"], cfg)
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
    np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["stage_updates"]) * 3, dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    rec = {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]),
        "blocks_per_stage": int(cfg["blocks_per_stage"]), "updates_per_block": int(cfg["updates_per_block"]),
        "stage_updates": int(cfg["stage_updates"]), "updates_total": int(cfg["stage_updates"]) * 3,
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params": int(w.size + c.size), "analytic_mac_per_example": int(int(cfg["horizon"]) * width * width),
        "replay_counts": [int(v) for v in cfg["replay_counts"]],
        "final_by_task": {t: {k: fm[f"{t}_{k}"] for k in ("val_nmse", "val_mean", "val_pass", "test_nmse", "test_mean", "test_pass")} for t in TASKS},
        "final_combined_test_mean": fm["combined_test_mean"],
        "task_test_pass_count": int(fm["task_test_pass_count"]),
        "all_three_test_pass": bool(fm["all_three_test_pass"]),
        "diagnostics": diag,
        "eval_action_sequence": [int(a) for a in roll["actions"]],
        "eval_probe_trace": roll["trace"],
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
    results = {}
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            results[rec["run_id"]] = rec
            passes = "".join("1" if rec["final_by_task"][t]["test_pass"] else "0" for t in TASKS)
            print(
                f"[{len(results)}/{len(tasks)}] {rec['run_id']} passABC={passes} A={rec['final_by_task']['taskA']['test_mean']:.4e} "
                f"B={rec['final_by_task']['taskB']['test_mean']:.4e} C={rec['final_by_task']['taskC']['test_mean']:.4e} "
                f"combined={rec['final_combined_test_mean']:.4e} actions={rec['eval_action_sequence']} cpu={rec['cpu_seconds']:.2f}s",
                flush=True,
            )
    records = [results[f"H06RPL_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = [
        "run_id", "arm", "seed", "task_test_pass_count", "all_three_test_pass",
        "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "C_val_mean", "C_test_mean", "combined_test_mean",
        "overlap_A_B", "overlap_A_C", "overlap_B_C", "effective_neurons_A", "effective_neurons_B", "effective_neurons_C",
        "w_l1_mass", "effective_rank_w", "eval_action_sequence", "params", "cpu_seconds",
        "model_checkpoint", "model_checkpoint_sha256", "policy_checkpoint", "policy_checkpoint_sha256",
    ]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb, dg = r["final_by_task"], r["diagnostics"]
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_test_pass_count": r["task_test_pass_count"], "all_three_test_pass": r["all_three_test_pass"],
                "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"],
                "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"],
                "C_val_mean": fb["taskC"]["val_mean"], "C_test_mean": fb["taskC"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "overlap_A_B": dg["profile_overlap_A_vs_B"], "overlap_A_C": dg["profile_overlap_A_vs_C"], "overlap_B_C": dg["profile_overlap_B_vs_C"],
                "effective_neurons_A": dg["effective_neurons_A"], "effective_neurons_B": dg["effective_neurons_B"], "effective_neurons_C": dg["effective_neurons_C"],
                "w_l1_mass": dg["w_l1_mass"], "effective_rank_w": dg["effective_rank_w"],
                "eval_action_sequence": ",".join(str(x) for x in r["eval_action_sequence"]),
                "params": r["params"], "cpu_seconds": r["cpu_seconds"],
                "model_checkpoint": r["model_checkpoint"], "model_checkpoint_sha256": r["model_checkpoint_sha256"],
                "policy_checkpoint": r["policy_checkpoint"] or "", "policy_checkpoint_sha256": r["policy_checkpoint_sha256"] or "",
            })
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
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
            "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    base = summary["NO_REPLAY"]
    fixed_bases = ("NO_REPLAY", "FIXED_ONE", "FIXED_THREE")
    criteria, verdicts = {}, {}
    any_supported = False
    for arm in RL_ARMS:
        a = summary[arm]
        ret = bool(
            a["median_A_test_mean"] < base["median_A_test_mean"]
            and a["median_B_test_mean"] < base["median_B_test_mean"]
            and a["A_test_pass_count"] >= base["A_test_pass_count"]
            and a["B_test_pass_count"] >= base["B_test_pass_count"]
        )
        acq = bool(a["median_C_test_mean"] <= base["median_C_test_mean"] and a["C_test_pass_count"] >= base["C_test_pass_count"])
        beats = {}
        for fb in fixed_bases:
            b = summary[fb]
            beats[f"beats_{fb.lower()}"] = bool(a["task_test_pass_count"] >= b["task_test_pass_count"] and a["median_combined_test_mean"] < b["median_combined_test_mean"])
        supported = bool(ret and acq and all(beats.values()))
        criteria[arm] = {"retention_improved": ret, "acquisition_preserved": acq, **beats, "arm_supported": supported}
        verdicts[arm] = f"H06_RL_{arm}_REPLAY_SCHEDULING_SUPPORTED" if supported else f"H06_RL_{arm}_REPLAY_SCHEDULING_NOT_SUPPORTED"
        any_supported = any_supported or supported
    for fb in fixed_bases:
        b = summary[fb]
        ret = bool(
            b["median_A_test_mean"] < base["median_A_test_mean"]
            and b["median_B_test_mean"] < base["median_B_test_mean"]
            and b["A_test_pass_count"] >= base["A_test_pass_count"]
            and b["B_test_pass_count"] >= base["B_test_pass_count"]
        ) if fb != "NO_REPLAY" else False
        acq = bool(b["median_C_test_mean"] <= base["median_C_test_mean"] and b["C_test_pass_count"] >= base["C_test_pass_count"]) if fb != "NO_REPLAY" else True
        criteria[fb] = {"retention_improved": ret, "acquisition_preserved": acq, "reference": fb == "NO_REPLAY"}
        verdicts[fb] = "H06_REPLAY_REFERENCE" if fb == "NO_REPLAY" else ("H06_REPLAY_FIXED_SUPPORTED" if (ret and acq) else "H06_REPLAY_FIXED_NOT_SUPPORTED")
    verdicts["overall"] = "H06_RL_REPLAY_SCHEDULING_SUPPORTED" if any_supported else "H06_RL_REPLAY_SCHEDULING_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_rl_replay_scheduling",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2498,
        "cumulative_learning_attempts": 2516, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params,3 stagesx10 blocksx200 updates=6000, replay counts0-3,50 meta-episodes per RL seed,3 fresh seeds, CPU NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing), probe-state MDP; verifier replays evaluation episodes and diagnostics from checkpoints but not meta-training trajectories; stored-data replay assumed free (no memory/transport economics); single-neuron ablation proxy only; no full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
