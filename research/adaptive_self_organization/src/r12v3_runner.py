"""R12 cumulative circuit-level reuse v3 runner (18 fresh runs)."""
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
from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data, _phi0_value, _poly_coeffs,
    forward as kernel_forward, loss_grad as kernel_loss_grad,
)
EXP_OUT = ROOT / "experiments" / "r12_cumulative_circuit_reuse_v3"
CONFIG_PATH = ROOT / "configs" / "r12_cumulative_circuit_reuse_v3.json"
MANIFEST_PATH = EXP_OUT / "r12v3_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_r12_cumulative_circuit_reuse_v3"))
DATASET_PATH = ARCHIVE / "data" / "r12v3_dataset.npz"
VERSION = "r12_cumulative_circuit_reuse_v3"
TASKS = ("taskP1", "taskP2", "taskP3")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
FIXED_ACTION = {"SCRATCH_P3": 0, "PRETRAIN_CURRENT": 0, "PRETRAIN_EQUAL_JOINT": 1}
HIDDEN = list(range(12))


class ActorCritic(nn.Module):
    def __init__(self, state_dim=7, hidden=32, n_actions=3):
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


def probe_losses3(w, c, x_probe, y_probe, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    out = []
    for tid, task in enumerate(TASKS):
        pred = kernel_forward(x_probe[tid], w, c, horizon, "A2")
        out.append(float(np.mean(nmse_outputs(pred, y_probe[task], inv[task], active))))
    return out[0], out[1], out[2]


def state_vec(q1, q2, q3, block, blocks, prev_action):
    onehot = np.zeros(3, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q1), math.log1p(q2), math.log1p(q3), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def validation_p3_pass(w, c, arrays, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    pred = kernel_forward(arrays["x_val_P3"], w, c, horizon, "A2")
    nm = nmse_outputs(pred, arrays["y_taskP3_validation"], inv["taskP3"], active)
    return bool(np.all(nm <= gate))


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    pretrain_updates = 0 if arm == "SCRATCH_P3" else int(cfg["pretrain_updates"])
    blocks, upb = int(cfg["blocks"]), int(cfg["updates_per_block"])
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

    for _ in range(pretrain_updates):
        g1, c1 = task_grad("taskP1")
        g2, c2 = task_grad("taskP2")
        w, c = adaptive_adam(w, c, opt, 0.5 * (g1 + g2), 0.5 * (c1 + c2), lr, clip)
    q1, q2, q3 = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    trace = []
    if mode == "eval":
        trace.append({
            "block": 0, "q1": q1, "q2": q2, "q3": q3,
            "val_pass_P3": validation_p3_pass(w, c, arrays, inv, cfg),
        })
    actions, transitions = [], []
    prev_action = None
    for block in range(blocks):
        state = state_vec(q1, q2, q3, block, blocks, prev_action)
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
        j_before = (q1 + q2 + q3) / 3.0
        for _ in range(upb):
            if action == 0:
                gw, gc = task_grad("taskP3")
            elif action == 1:
                grads = [task_grad(t) for t in TASKS]
                gw = sum(g[0] for g in grads) / 3.0
                gc = sum(g[1] for g in grads) / 3.0
            else:
                gcur = task_grad("taskP3")
                gprev = [task_grad("taskP1"), task_grad("taskP2")]
                gw = (2.0 * gcur[0] + gprev[0][0] + gprev[1][0]) / 4.0
                gc = (2.0 * gcur[1] + gprev[0][1] + gprev[1][1]) / 4.0
            w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
        q1b, q2b, q3b = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
        j_after = (q1b + q2b + q3b) / 3.0
        reward = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
        if mode == "meta":
            s_next = state_vec(q1b, q2b, q3b, block + 1, blocks, action)
            transitions.append({
                "state": state, "next_state": s_next, "action": int(action),
                "reward": reward, "done": bool(block == blocks - 1), "logp": float(logp),
            })
        else:
            trace.append({
                "block": block + 1, "q1": q1b, "q2": q2b, "q3": q3b,
                "val_pass_P3": validation_p3_pass(w, c, arrays, inv, cfg),
            })
        prev_action = action
        q1, q2, q3 = q1b, q2b, q3b
    return {"w": w, "c": c, "actions": actions, "trace": trace, "transitions": transitions}


def train_meta_policy(arm, cfg, seed, arrays):
    policy = ActorCritic(7, int(cfg["policy_hidden"]), 3)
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
    out["preexisting_test_pass_count"] = int(out["taskP1_test_pass"]) + int(out["taskP2_test_pass"])
    return out


def diagnostics(w, c, arrays, inv, cfg):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    profs, tops, effs = [], [], []
    for tid, task in enumerate(TASKS):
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
        top = list(np.argsort(-prof)[:4])
        profs.append(prof)
        tops.append(set(int(j) for j in top))
        effs.append(float(eff))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    ov12 = float(np.sum(np.minimum(profs[0], profs[1])))
    jac12 = jaccard(tops[0], tops[1])
    ov3_old = 0.5 * (float(np.sum(np.minimum(profs[2], profs[0]))) + float(np.sum(np.minimum(profs[2], profs[1]))))
    jac3_old = 0.5 * (jaccard(tops[2], tops[0]) + jaccard(tops[2], tops[1]))
    sv = np.linalg.svd(w, compute_uv=False)
    p = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    return {
        "profile_overlap_P3_vs_P12": ov3_old,
        "top4_jaccard_P3_vs_P12": jac3_old,
        "profile_overlap_P1_vs_P2": ov12,
        "top4_jaccard_P1_vs_P2": jac12,
        "effective_neurons_P1": effs[0], "effective_neurons_P2": effs[1], "effective_neurons_P3": effs[2],
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {"raw_train": data["raw_train"], "raw_probe": data["raw_probe"], "raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for task_name in TASKS:
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
        arrays[f"x_train_{task_name}"] = embed(data["raw_train"], width, TASKS.index(task_name))
        arrays[f"x_validation_{task_name}"] = embed(data["raw_validation"], width, TASKS.index(task_name))
        arrays[f"x_test_{task_name}"] = embed(data["raw_test"], width, TASKS.index(task_name))
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in TASKS}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in TASKS}
    arrays["x_probe"] = [embed(data["raw_probe"], width, tid) for tid in range(3)]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in TASKS}
    arrays["x_val_P3"] = arrays["x_validation_taskP3"]
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in TASKS}
    seed = int(seed)
    rid = f"R12V3_{arm}_s{seed}"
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
    trace = roll["trace"]
    first_gate_update = None
    for entry in trace:
        if entry["val_pass_P3"]:
            first_gate_update = int(entry["block"]) * int(cfg["updates_per_block"])
            break
    first_gate_value = int(first_gate_update if first_gate_update is not None else cfg["censored_update_value"])
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
    np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["pretrain_updates"]) + int(cfg["blocks"]) * int(cfg["updates_per_block"]), dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    rec = {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]), "blocks": int(cfg["blocks"]),
        "updates_per_block": int(cfg["updates_per_block"]), "pretrain_updates": int(cfg["pretrain_updates"]),
        "stage2_updates": int(cfg["blocks"]) * int(cfg["updates_per_block"]),
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params": int(w.size + c.size), "analytic_mac_per_example": int(int(cfg["horizon"]) * width * width),
        "first_gate_update": first_gate_update, "first_gate_value": int(first_gate_value),
        "final_by_task": {t: {k: fm[f"{t}_{k}"] for k in ("val_nmse", "val_mean", "val_pass", "test_nmse", "test_mean", "test_pass")} for t in TASKS},
        "final_combined_test_mean": fm["combined_test_mean"],
        "task_test_pass_count": int(fm["task_test_pass_count"]),
        "preexisting_test_pass_count": int(fm["preexisting_test_pass_count"]),
        "diagnostics": diag,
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
    results = {}
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            results[rec["run_id"]] = rec
            passes = "".join("1" if rec["final_by_task"][t]["test_pass"] else "0" for t in TASKS)
            print(
                f"[{len(results)}/{len(tasks)}] {rec['run_id']} passP1P2P3={passes} first_gate={rec['first_gate_value']} "
                f"combined_test={rec['final_combined_test_mean']:.4e} overlap={rec['diagnostics']['profile_overlap_P3_vs_P12']:.3f} "
                f"jac={rec['diagnostics']['top4_jaccard_P3_vs_P12']:.3f} actions={rec['eval_action_sequence']} cpu={rec['cpu_seconds']:.2f}s",
                flush=True,
            )
    records = [results[f"R12V3_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = [
        "run_id", "arm", "seed", "task_test_pass_count", "preexisting_test_pass_count", "first_gate_update",
        "first_gate_value", "p1_test_mean", "p2_test_mean", "p3_test_mean", "combined_test_mean",
        "profile_overlap_P3_vs_P12", "top4_jaccard_P3_vs_P12", "profile_overlap_P1_vs_P2",
        "top4_jaccard_P1_vs_P2", "effective_neurons_P3", "w_l1_mass", "effective_rank_w",
        "eval_action_sequence", "params", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256",
        "policy_checkpoint", "policy_checkpoint_sha256",
    ]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_test_pass_count": r["task_test_pass_count"], "preexisting_test_pass_count": r["preexisting_test_pass_count"],
                "first_gate_update": r["first_gate_update"] if r["first_gate_update"] is not None else "",
                "first_gate_value": r["first_gate_value"], "p1_test_mean": r["final_by_task"]["taskP1"]["test_mean"],
                "p2_test_mean": r["final_by_task"]["taskP2"]["test_mean"], "p3_test_mean": r["final_by_task"]["taskP3"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "profile_overlap_P3_vs_P12": r["diagnostics"]["profile_overlap_P3_vs_P12"],
                "top4_jaccard_P3_vs_P12": r["diagnostics"]["top4_jaccard_P3_vs_P12"],
                "profile_overlap_P1_vs_P2": r["diagnostics"]["profile_overlap_P1_vs_P2"],
                "top4_jaccard_P1_vs_P2": r["diagnostics"]["top4_jaccard_P1_vs_P2"],
                "effective_neurons_P3": r["diagnostics"]["effective_neurons_P3"], "w_l1_mass": r["diagnostics"]["w_l1_mass"],
                "effective_rank_w": r["diagnostics"]["effective_rank_w"],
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
            "p3_first_gate_median": float(statistics.median([r["first_gate_value"] for r in rs])),
            "p3_gated_count": int(sum(r["first_gate_update"] is not None for r in rs)),
            "p3_censored_count": int(sum(r["first_gate_update"] is None for r in rs)),
            "p3_final_test_pass_count": int(sum(r["final_by_task"]["taskP3"]["test_pass"] for r in rs)),
            "preexisting_test_pass_count": int(sum(r["preexisting_test_pass_count"] for r in rs)),
            "all_three_test_pass_count": int(sum(1 for r in rs if all(r["final_by_task"][t]["test_pass"] for t in TASKS))),
            "median_p1_test_mean": float(statistics.median([r["final_by_task"]["taskP1"]["test_mean"] for r in rs])),
            "median_p2_test_mean": float(statistics.median([r["final_by_task"]["taskP2"]["test_mean"] for r in rs])),
            "median_p3_test_mean": float(statistics.median([r["final_by_task"]["taskP3"]["test_mean"] for r in rs])),
            "median_combined_test_mean": float(statistics.median([r["final_combined_test_mean"] for r in rs])),
            "median_profile_overlap_P3_vs_P12": float(statistics.median([r["diagnostics"]["profile_overlap_P3_vs_P12"] for r in rs])),
            "median_top4_jaccard_P3_vs_P12": float(statistics.median([r["diagnostics"]["top4_jaccard_P3_vs_P12"] for r in rs])),
            "median_profile_overlap_P1_vs_P2": float(statistics.median([r["diagnostics"]["profile_overlap_P1_vs_P2"] for r in rs])),
            "median_effective_neurons_P3": float(statistics.median([r["diagnostics"]["effective_neurons_P3"] for r in rs])),
            "median_w_l1_mass": float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rs])),
            "median_effective_rank_w": float(statistics.median([r["diagnostics"]["effective_rank_w"] for r in rs])),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    scratch = summary["SCRATCH_P3"]
    criteria, verdicts = {}, {}
    any_supported = False
    for arm in cfg["arms"]:
        if arm == "SCRATCH_P3":
            continue
        a = summary[arm]
        acq = bool(a["p3_first_gate_median"] < scratch["p3_first_gate_median"] and a["p3_final_test_pass_count"] >= scratch["p3_final_test_pass_count"])
        old_ok = bool(a["preexisting_test_pass_count"] == 6)
        circ = bool(a["median_profile_overlap_P3_vs_P12"] >= float(cfg["thresholds"]["profile_overlap"]) and a["median_top4_jaccard_P3_vs_P12"] >= float(cfg["thresholds"]["top4_jaccard"]))
        supported = bool(acq and old_ok and circ)
        criteria[arm] = {"acquisition_cost_reduced": acq, "old_tasks_retained": old_ok, "circuit_reuse_evidence": circ, "arm_supported": supported}
        verdicts[arm] = f"R12_{arm}_CUMULATIVE_REUSE_SUPPORTED" if supported else f"R12_{arm}_CUMULATIVE_REUSE_NOT_SUPPORTED"
        any_supported = any_supported or supported
    verdicts["overall"] = "R12_CUMULATIVE_CIRCUIT_REUSE_V3_SUPPORTED" if any_supported else "R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_cumulative_circuit_reuse",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2318,
        "cumulative_learning_attempts": 2336, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic shared-basis P1/P2 pretrain plus P3 acquisition quadratic proxy, one width14 K1 A2 model308 params, pretrain5000+Stage2 12x250=3000 updates, three scheduling modes,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy; neuron ablation is single-neuron validation-input intervention proxy only; verifier replays evaluation episodes and diagnostics from saved policy/model checkpoints but not meta-training trajectories; no multi-neuron lesion/circuit equivalence/economic movement-cost, language/KV-cache/scaled architecture/biological or broad R12/H08/R07/H06/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
