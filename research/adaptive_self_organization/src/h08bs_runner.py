"""H08/R07 RL-selected primitive pretraining from candidate pool v6 runner (18 fresh runs)."""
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
EXP_OUT = ROOT / "experiments" / "h08_rl_basis_selection_v6"
CONFIG_PATH = ROOT / "configs" / "h08_rl_basis_selection_v6.json"
MANIFEST_PATH = EXP_OUT / "h08bs_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_selection_v6"))
DATASET_PATH = ARCHIVE / "data" / "h08bs_dataset.npz"
VERSION = "h08_rl_basis_selection_v6"
CANDIDATES = ("taskP1", "taskP2", "taskD1", "taskD2")
EVAL_TASKS = ("taskP1", "taskP2", "taskH")
ALL_TASKS = ("taskP1", "taskP2", "taskD1", "taskD2", "taskH")
RL_ARMS = ("REINFORCE", "A2C", "PPO")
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


def task_channel(task):
    return ALL_TASKS.index(task)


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


def probe_losses(w, c, x_probe, y_probe, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    out = []
    for task in ALL_TASKS:
        pred = kernel_forward(x_probe[task], w, c, horizon, "A2")
        out.append(float(np.mean(nmse_outputs(pred, y_probe[task], inv[task], active))))
    return out  # order ALL_TASKS


def state_vec(q, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q[i]) for i in range(5)] + [block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def validation_H_pass(w, c, arrays, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    pred = kernel_forward(arrays["x_validation_taskH"], w, c, horizon, "A2")
    nm = nmse_outputs(pred, arrays["y_taskH_validation"], inv["taskH"], active)
    return bool(np.all(nm <= gate))


def fixed_pretrain_actions(arm, blocks):
    if arm == "NO_PRETRAIN_JOINT":
        return []
    if arm == "FIXED_ALTERNATE_USEFUL":
        return [0 if b % 2 == 0 else 1 for b in range(blocks)]
    if arm == "FIXED_ROUNDROBIN_ALL":
        return [b % 4 for b in range(blocks)]
    return None


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    p_blocks, p_upb = int(cfg["pretrain_blocks"]), int(cfg["updates_per_pretrain_block"])
    s_blocks, s_upb = int(cfg["stage2_blocks"]), int(cfg["stage2_updates_per_block"])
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

    def probe_pair(w_, c_):
        return probe_losses(w_, c_, arrays["x_probe"], arrays["y_probe"], inv, cfg)

    q0 = probe_pair(w, c)
    J0 = (q0[0] + q0[1] + q0[4]) / 3.0
    transitions = []
    pretrain_actions = []
    prev_action = None
    q = q0
    fixed_actions = fixed_pretrain_actions(arm, p_blocks)
    if arm != "NO_PRETRAIN_JOINT":
        for block in range(p_blocks):
            state = state_vec(q, block, p_blocks, prev_action)
            logp = None
            if fixed_actions is not None:
                action = int(fixed_actions[block])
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
            pretrain_actions.append(int(action))
            task = CANDIDATES[int(action)]
            for _ in range(p_upb):
                gw, gc = task_grad(task)
                w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            q = probe_pair(w, c)
            if mode == "meta":
                transitions.append({
                    "state": state, "action": int(action), "reward": 0.0, "done": False,
                    "logp": float(logp), "next_state": state_vec(q, block + 1, p_blocks, action),
                })
            prev_action = action
    # Stage2 fixed equal-joint over P1,P2,H
    trace = []
    if mode == "eval":
        trace.append({"block": 0, **{f"q{t}": q[i] for i, t in enumerate(ALL_TASKS)}, "val_pass_H": validation_H_pass(w, c, arrays, inv, cfg)})
    for block in range(s_blocks):
        for _ in range(s_upb):
            grads = [task_grad(t) for t in EVAL_TASKS]
            gw = sum(g[0] for g in grads) / 3.0
            gc = sum(g[1] for g in grads) / 3.0
            w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
        q = probe_pair(w, c)
        if mode == "eval":
            trace.append({"block": block + 1, **{f"q{t}": q[i] for i, t in enumerate(ALL_TASKS)}, "val_pass_H": validation_H_pass(w, c, arrays, inv, cfg)})
    if mode == "meta":
        Jfinal = (q[0] + q[1] + q[4]) / 3.0
        R = float(math.log((J0 + 1e-6) / (Jfinal + 1e-6)))
        if transitions:
            transitions[-1]["reward"] = R
            transitions[-1]["done"] = True
        return {"w": w, "c": c, "pretrain_actions": pretrain_actions, "trace": trace, "transitions": transitions, "terminal_reward": R}
    return {"w": w, "c": c, "pretrain_actions": pretrain_actions, "trace": trace, "transitions": transitions, "terminal_reward": None}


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
    for task in ALL_TASKS:
        for split in ("validation", "test"):
            x = arrays[f"x_{split}_{task}"]
            y = arrays[f"y_{task}_{split}"]
            vv = [float(v) for v in nmse_outputs(kernel_forward(x, w, c, horizon, "A2"), y, inv[task], active)]
            tag = "val" if split == "validation" else "test"
            out[f"{task}_{tag}_nmse"] = vv
            out[f"{task}_{tag}_mean"] = float(np.mean(vv))
            out[f"{task}_{tag}_pass"] = bool(np.all(np.array(vv) <= gate))
    out["combined_test_mean"] = sum(out[f"{t}_test_mean"] for t in EVAL_TASKS) / 3.0
    out["task_test_pass_count"] = sum(int(out[f"{t}_test_pass"]) for t in EVAL_TASKS)
    out["preexisting_test_pass_count"] = int(out["taskP1_test_pass"]) + int(out["taskP2_test_pass"])
    return out


def diagnostics(w, c, arrays, inv, cfg):
    active = tuple(int(v) for v in cfg["active_times"])
    profs, tops, effs = [], [], []
    for task in EVAL_TASKS:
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
        top = set(int(j) for j in np.argsort(-prof)[:4])
        profs.append(prof)
        tops.append(top)
        effs.append(float(eff))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    sv = np.linalg.svd(w, compute_uv=False)
    p = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    return {
        "profile_overlap_H_vs_P12": 0.5 * (float(np.sum(np.minimum(profs[2], profs[0]))) + float(np.sum(np.minimum(profs[2], profs[1])))),
        "top4_jaccard_H_vs_P12": 0.5 * (jaccard(tops[2], tops[0]) + jaccard(tops[2], tops[1])),
        "profile_overlap_P1_vs_P2": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_P1_vs_P2": jaccard(tops[0], tops[1]),
        "effective_neurons_P1": effs[0], "effective_neurons_P2": effs[1], "effective_neurons_H": effs[2],
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {"raw_train": data["raw_train"], "raw_probe": data["raw_probe"], "raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for task_name in ALL_TASKS:
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
        tid = task_channel(task_name)
        arrays[f"x_train_{task_name}"] = embed(data["raw_train"], width, tid)
        arrays[f"x_validation_{task_name}"] = embed(data["raw_validation"], width, tid)
        arrays[f"x_test_{task_name}"] = embed(data["raw_test"], width, tid)
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in ALL_TASKS}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in ALL_TASKS}
    arrays["x_probe"] = {t: embed(data["raw_probe"], width, task_channel(t)) for t in ALL_TASKS}
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in ALL_TASKS}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ALL_TASKS}
    seed = int(seed)
    rid = f"H08BS_{arm}_s{seed}"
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
        if entry["val_pass_H"]:
            first_gate_update = int(entry["block"]) * int(cfg["stage2_updates_per_block"])
            break
    first_gate_value = int(first_gate_update if first_gate_update is not None else cfg["censored_update_value"])
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
    np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["pretrain_updates"]) + int(cfg["stage2_updates"]), dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    rec = {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]),
        "pretrain_blocks": int(cfg["pretrain_blocks"]), "updates_per_pretrain_block": int(cfg["updates_per_pretrain_block"]),
        "stage2_blocks": int(cfg["stage2_blocks"]), "stage2_updates_per_block": int(cfg["stage2_updates_per_block"]),
        "pretrain_updates": int(cfg["pretrain_updates"]), "stage2_updates": int(cfg["stage2_updates"]),
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params": int(w.size + c.size), "analytic_mac_per_example": int(int(cfg["horizon"]) * width * width),
        "first_gate_update": first_gate_update, "first_gate_value": int(first_gate_value),
        "final_by_task": {t: {k: fm[f"{t}_{k}"] for k in ("val_nmse", "val_mean", "val_pass", "test_nmse", "test_mean", "test_pass")} for t in ALL_TASKS},
        "final_combined_test_mean": fm["combined_test_mean"],
        "task_test_pass_count": int(fm["task_test_pass_count"]),
        "preexisting_test_pass_count": int(fm["preexisting_test_pass_count"]),
        "diagnostics": diag,
        "pretrain_action_sequence": [int(a) for a in roll["pretrain_actions"]],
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
            passes = "".join("1" if rec["final_by_task"][t]["test_pass"] else "0" for t in EVAL_TASKS)
            print(
                f"[{len(results)}/{len(tasks)}] {rec['run_id']} passP1P2H={passes} first_gate={rec['first_gate_value']} "
                f"combined_test={rec['final_combined_test_mean']:.4e} overlap={rec['diagnostics']['profile_overlap_H_vs_P12']:.3f} "
                f"jac={rec['diagnostics']['top4_jaccard_H_vs_P12']:.3f} pretrain_actions={rec['pretrain_action_sequence']} cpu={rec['cpu_seconds']:.2f}s",
                flush=True,
            )
    records = [results[f"H08BS_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = [
        "run_id", "arm", "seed", "task_test_pass_count", "preexisting_test_pass_count", "first_gate_update",
        "first_gate_value", "p1_test_mean", "p2_test_mean", "h_test_mean", "combined_test_mean",
        "profile_overlap_H_vs_P12", "top4_jaccard_H_vs_P12", "profile_overlap_P1_vs_P2",
        "top4_jaccard_P1_vs_P2", "effective_neurons_H", "w_l1_mass", "effective_rank_w",
        "pretrain_action_sequence", "params", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256",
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
                "p2_test_mean": r["final_by_task"]["taskP2"]["test_mean"], "h_test_mean": r["final_by_task"]["taskH"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "profile_overlap_H_vs_P12": r["diagnostics"]["profile_overlap_H_vs_P12"],
                "top4_jaccard_H_vs_P12": r["diagnostics"]["top4_jaccard_H_vs_P12"],
                "profile_overlap_P1_vs_P2": r["diagnostics"]["profile_overlap_P1_vs_P2"],
                "top4_jaccard_P1_vs_P2": r["diagnostics"]["top4_jaccard_P1_vs_P2"],
                "effective_neurons_H": r["diagnostics"]["effective_neurons_H"], "w_l1_mass": r["diagnostics"]["w_l1_mass"],
                "effective_rank_w": r["diagnostics"]["effective_rank_w"],
                "pretrain_action_sequence": ",".join(str(x) for x in r["pretrain_action_sequence"]),
                "params": r["params"], "cpu_seconds": r["cpu_seconds"],
                "model_checkpoint": r["model_checkpoint"], "model_checkpoint_sha256": r["model_checkpoint_sha256"],
                "policy_checkpoint": r["policy_checkpoint"] or "", "policy_checkpoint_sha256": r["policy_checkpoint_sha256"] or "",
            })
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "h_first_gate_median": float(statistics.median([r["first_gate_value"] for r in rs])),
            "h_gated_count": int(sum(r["first_gate_update"] is not None for r in rs)),
            "h_censored_count": int(sum(r["first_gate_update"] is None for r in rs)),
            "h_final_test_pass_count": int(sum(r["final_by_task"]["taskH"]["test_pass"] for r in rs)),
            "preexisting_test_pass_count": int(sum(r["preexisting_test_pass_count"] for r in rs)),
            "all_three_test_pass_count": int(sum(1 for r in rs if all(r["final_by_task"][t]["test_pass"] for t in EVAL_TASKS))),
            "median_p1_test_mean": float(statistics.median([r["final_by_task"]["taskP1"]["test_mean"] for r in rs])),
            "median_p2_test_mean": float(statistics.median([r["final_by_task"]["taskP2"]["test_mean"] for r in rs])),
            "median_h_test_mean": float(statistics.median([r["final_by_task"]["taskH"]["test_mean"] for r in rs])),
            "median_combined_test_mean": float(statistics.median([r["final_combined_test_mean"] for r in rs])),
            "median_profile_overlap_H_vs_P12": float(statistics.median([r["diagnostics"]["profile_overlap_H_vs_P12"] for r in rs])),
            "median_top4_jaccard_H_vs_P12": float(statistics.median([r["diagnostics"]["top4_jaccard_H_vs_P12"] for r in rs])),
            "median_effective_neurons_H": float(statistics.median([r["diagnostics"]["effective_neurons_H"] for r in rs])),
            "median_w_l1_mass": float(statistics.median([r["diagnostics"]["w_l1_mass"] for r in rs])),
            "median_effective_rank_w": float(statistics.median([r["diagnostics"]["effective_rank_w"] for r in rs])),
            "pretrain_sequences_by_seed": {str(r["seed"]): r["pretrain_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]), "analytic_mac_per_example": int(rs[0]["analytic_mac_per_example"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    ref = summary["NO_PRETRAIN_JOINT"]
    criteria, verdicts = {}, {}
    any_supported = False
    any_rl_supported = False
    for arm in cfg["arms"]:
        if arm == "NO_PRETRAIN_JOINT":
            continue
        a = summary[arm]
        acq = bool(a["h_first_gate_median"] < ref["h_first_gate_median"] and a["h_final_test_pass_count"] >= ref["h_final_test_pass_count"])
        old_ok = bool(a["preexisting_test_pass_count"] == 6)
        circ = bool(a["median_profile_overlap_H_vs_P12"] >= float(cfg["thresholds"]["profile_overlap"]) and a["median_top4_jaccard_H_vs_P12"] >= float(cfg["thresholds"]["top4_jaccard"]))
        supported = bool(acq and old_ok and circ)
        criteria[arm] = {"acquisition_cost_reduced": acq, "old_tasks_retained": old_ok, "circuit_reuse_evidence": circ, "arm_supported": supported}
        verdicts[arm] = f"H08_{arm}_BASIS_TRANSFER_SUPPORTED" if supported else f"H08_{arm}_BASIS_TRANSFER_NOT_SUPPORTED"
        any_supported = any_supported or supported
        if arm in RL_ARMS:
            any_rl_supported = any_rl_supported or supported
    verdicts["any_supported"] = "H08_BASIS_TRANSFER_ANY_SUPPORTED" if any_supported else "H08_BASIS_TRANSFER_ANY_NOT_SUPPORTED"
    verdicts["overall_rl"] = "H08_RL_BASIS_SELECTION_V6_SUPPORTED" if any_rl_supported else "H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_rl_basis_selection",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2414,
        "cumulative_learning_attempts": 2432, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic candidate pool of two quadratic-basis useful tasks plus two cubic-basis distractors and held-out quadratic composite, one width14 K1 A2 model308 params, pretrain10x200=2000 + Stage2 12x250=3000 updates,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy; single-neuron validation ablation proxy only; verifier replays evaluation episodes and diagnostics from saved checkpoints but not meta-training trajectories; no full primitive discovery/equivalence/economic movement cost, language/KV-cache/scaled architecture/biological or broad H08/R07/H06/R12/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
