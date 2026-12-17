"""H10/R11 D4 four-view rule consistency with RL-selected task/JEPA/equivariance modes v2 runner (18 fresh runs)."""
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
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h10_d4_jepa_rl_rule_v2"
CONFIG_PATH = ROOT / "configs" / "h10_d4_jepa_rl_rule_v2.json"
MANIFEST_PATH = EXP_OUT / "h10d4j_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_d4_jepa_rl_rule_v2"))
DATASET_PATH = ARCHIVE / "data" / "h10d4j_dataset.npz"
VERSION = "h10_d4_jepa_rl_rule_v2"
RL_ARMS = ("REINFORCE", "A2C", "PPO")
SIGNS_NP = np.array([[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=np.float64)
FIXED_ACTION = {"SUPERVISED": 0, "FIXED_JEPA": 1, "FIXED_EQUIV": 2}


class ActorCritic(nn.Module):
    def __init__(self, state_dim=9, hidden=32, n_actions=4):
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


def targets_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([0.25 * (u * u - v * v), 0.5 * u * v, 0.25 * (u * u + v * v)])


def views_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return [raw, np.column_stack([-v, u]), np.column_stack([u, -v]), np.column_stack([v, u])]


def cka(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    return float(np.linalg.norm(a.T @ b, "fro") ** 2 / max((np.linalg.norm(a.T @ a, "fro") ** 2 * np.linalg.norm(b.T @ b, "fro") ** 2) ** 0.5, 1e-300))


def state_vec(q, r, alg, jpm, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(q), math.log1p(r), math.log1p(alg), math.log1p(jpm), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def probe_metrics(net, probe_t, y_probe, invvar, denom):
    with torch.no_grad():
        outs, states = [], []
        for t in probe_t:
            o, s = net.forward_raw(t)
            outs.append(o.numpy().astype(np.float64))
            states.append(s)
    q = sum(float(np.mean((outs[v] - y_probe[v]) ** 2 * invvar)) for v in range(4)) / 4.0
    r = sum(float(np.mean((outs[v] - outs[0] * SIGNS_NP[v]) ** 2 * invvar)) for v in range(1, 4)) / 3.0
    a = 0.0
    for v in range(4):
        res = outs[v][:, 0] ** 2 + outs[v][:, 1] ** 2 - outs[v][:, 2] ** 2
        a += float(np.mean(res * res) / denom) / 4.0
    jpm = 0.0
    with torch.no_grad():
        for v in range(1, 4):
            for t in range(len(states[0])):
                jpm += float(((net.pred(states[0][t]) - states[v][t]) ** 2).mean().item()) / 18.0
    return float(q), float(r), float(a), float(jpm)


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
            jpm = 0.0
            with torch.no_grad():
                for v in range(1, 4):
                    for t in range(len(res[0][1])):
                        jpm += float(((net.pred(res[0][1][t]) - res[v][1][t]) ** 2).mean().item()) / 18.0
            out["equivariance_error"] = r
            out["algebraic_identity_error"] = a
            out["latent_cka"] = float(np.mean(ckas))
            out["jepa_prediction_mse"] = jpm
    return out


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    pred_h, tau = int(cfg["pred_hidden"]), float(cfg["ema_tau"])
    blocks, upb, batch = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"])
    lr, clip = float(cfg["learning_rate"]), float(cfg["clip"])
    invvar, denom = arrays["invvar"], arrays["denom"]
    torch.manual_seed(int(init_seed))
    net = ArcJEPA2Net(width, pred_h, horizon, tau)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(int(rng_seed))
    probe_t = [torch.tensor(arrays["raw_probe_views"][v], dtype=torch.float32) for v in range(4)]
    t_signs = [torch.tensor(SIGNS_NP[v], dtype=torch.float32) for v in range(4)]
    raw_tr, y_tr = arrays["raw_train_views"], arrays["y_train_views"]
    q, r, alg, jpm0 = probe_metrics(net, probe_t, arrays["y_probe_views"], invvar, denom)
    trace = []
    if mode == "eval":
        trace.append({"block": 0, "q": q, "r": r, "a": alg, "jpm": jpm0, "J": (q + r + alg) / 3.0})
    actions, transitions = [], []
    prev_action = None
    for block in range(blocks):
        state = state_vec(q, r, alg, jpm0, block, blocks, prev_action)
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
        lam_j = float(cfg["lambda_jepa_values"][action])
        lam_e = float(cfg["lambda_equiv_values"][action])
        j_before = (q + r + alg) / 3.0
        for _ in range(upb):
            idx = rng.integers(0, len(raw_tr[0]), batch)
            opt.zero_grad()
            raws = [torch.tensor(raw_tr[v][idx], dtype=torch.float32) for v in range(4)]
            ys = [torch.tensor(y_tr[v][idx], dtype=torch.float32) for v in range(4)]
            outs, states = [], []
            for v in range(4):
                ov, sv = net.forward_raw(raws[v])
                outs.append(ov)
                states.append(sv)
            task = sum(((outs[v] - ys[v]) ** 2).mean() for v in range(4)) / 4.0
            loss = task
            if lam_e > 0.0:
                pen = sum(((outs[v] - outs[0] * t_signs[v]) ** 2).mean() for v in range(1, 4)) / 3.0
                loss = loss + lam_e * pen
            if lam_j > 0.0:
                jpm = 0.0
                with torch.no_grad():
                    target_states = [None] * 4
                    for v in range(1, 4):
                        _, tv = net.forward_raw(raws[v], use_target=True)
                        target_states[v] = tv
                count = 0
                for v in range(1, 4):
                    for t in range(len(states[0])):
                        jpm = jpm + ((net.pred(states[0][t]) - target_states[v][t]) ** 2).mean()
                        count += 1
                loss = loss + lam_j * (jpm / count)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
            opt.step()
            net.update_target()
        q2, r2, a2, jpm2 = probe_metrics(net, probe_t, arrays["y_probe_views"], invvar, denom)
        j_after = (q2 + r2 + a2) / 3.0
        reward = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
        if mode == "meta":
            s_next = state_vec(q2, r2, a2, jpm2, block + 1, blocks, action)
            transitions.append({"state": state, "next_state": s_next, "action": int(action), "reward": reward, "done": bool(block == blocks - 1), "logp": float(logp)})
        else:
            trace.append({"block": block + 1, "q": q2, "r": r2, "a": a2, "jpm": jpm2, "J": j_after})
        prev_action = action
        q, r, alg, jpm0 = q2, r2, a2, jpm2
    return {"net": net, "actions": actions, "trace": trace, "transitions": transitions}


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


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    arrays = {}
    for split in ("train", "probe", "validation", "test"):
        raw = data[f"raw_{split}"]
        base_y = targets_np(raw)
        rv = views_np(raw)
        yv = [targets_np(rv[v]) for v in range(4)]
        if not all(np.allclose(yv[v], base_y * SIGNS_NP[v]) for v in range(1, 4)):
            raise RuntimeError("D4 target transform mismatch")
        arrays[f"raw_{split}_views"] = rv
        arrays[f"y_{split}_views"] = yv
    invvar = 1.0 / arrays["y_train_views"][0].var(axis=0, ddof=0)
    denom = float(np.mean((arrays["y_train_views"][0] ** 2).sum(axis=1) ** 2))
    arrays["invvar"] = invvar
    arrays["denom"] = denom
    seed = int(seed)
    rid = f"H10D4J_{arm}_s{seed}"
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
    net = roll["net"]
    fm = final_metrics(net, arrays, invvar, denom, float(cfg["gate"]))
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.pt"
    torch.save(net.state_dict(), ck)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    joint = (fm["final_test_mean"] + fm["equivariance_error"] + fm["algebraic_identity_error"]) / 3.0
    rec = {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": int(cfg["width"]), "horizon": int(cfg["horizon"]),
        "blocks": int(cfg["blocks"]), "updates_per_block": int(cfg["updates_per_block"]),
        "updates_total": int(cfg["blocks"]) * int(cfg["updates_per_block"]),
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params_W": int(net.W.numel()), "params_pred": int(sum(p.numel() for p in net.pred.parameters())),
        "params_total": int(sum(p.numel() for p in net.parameters())),
        "lambda_jepa_values": [float(v) for v in cfg["lambda_jepa_values"]],
        "lambda_equiv_values": [float(v) for v in cfg["lambda_equiv_values"]],
        "final_val_nmse": fm["final_val_nmse"], "final_test_nmse": fm["final_test_nmse"],
        "final_val_pass": fm["final_val_pass"], "final_test_pass": fm["final_test_pass"],
        "final_val_mean": fm["final_val_mean"], "final_test_mean": fm["final_test_mean"],
        "equivariance_error": fm["equivariance_error"], "algebraic_identity_error": fm["algebraic_identity_error"],
        "latent_cka": fm["latent_cka"], "jepa_prediction_mse": fm["jepa_prediction_mse"],
        "joint_objective_test": float(joint),
        "eval_action_sequence": [int(a) for a in roll["actions"]], "eval_probe_trace": roll["trace"],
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
            print(f"[{len(results)}/{len(tasks)}] {rec['run_id']} pass={rec['final_test_pass']} test={rec['final_test_mean']:.3e} equiv={rec['equivariance_error']:.3e} alg={rec['algebraic_identity_error']:.3e} jpm={rec['jepa_prediction_mse']:.3e} cka={rec['latent_cka']:.3f} actions={rec['eval_action_sequence']} cpu={rec['cpu_seconds']:.1f}s", flush=True)
    records = [results[f"H10D4J_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "arm", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "equivariance_error", "algebraic_identity_error", "joint_objective_test", "latent_cka", "jepa_prediction_mse", "eval_action_sequence", "params_total", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256", "policy_checkpoint", "policy_checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields}
            row["eval_action_sequence"] = ",".join(str(x) for x in r["eval_action_sequence"])
            row["policy_checkpoint"] = row["policy_checkpoint"] or ""
            row["policy_checkpoint_sha256"] = row["policy_checkpoint_sha256"] or ""
            wr.writerow(row)
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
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
            "median_jepa_prediction_mse": float(statistics.median([r["jepa_prediction_mse"] for r in rs])),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params_total": int(rs[0]["params_total"]), "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    sup, fj, fe = summary["SUPERVISED"], summary["FIXED_JEPA"], summary["FIXED_EQUIV"]
    criteria, verdicts = {}, {}
    any_supported = False
    for arm in RL_ARMS:
        a = summary[arm]
        q_ok = bool(a["final_test_pass_count"] >= sup["final_test_pass_count"] and a["median_final_test_mean"] <= sup["median_final_test_mean"])
        r_ok = bool(a["median_equivariance_error"] < sup["median_equivariance_error"])
        al_ok = bool(a["median_algebraic_identity_error"] < sup["median_algebraic_identity_error"])
        supported = bool(q_ok and r_ok and al_ok)
        def desc(base):
            return {
                "quality_preserved": bool(a["final_test_pass_count"] >= base["final_test_pass_count"] and a["median_final_test_mean"] <= base["median_final_test_mean"]),
                "equivariance_lower": bool(a["median_equivariance_error"] < base["median_equivariance_error"]),
                "algebraic_lower": bool(a["median_algebraic_identity_error"] < base["median_algebraic_identity_error"]),
            }
        criteria[arm] = {
            "quality_preserved": q_ok, "equivariance_improved": r_ok, "algebraic_improved": al_ok,
            "arm_supported": supported,
            "descriptive_vs_fixed_jepa": desc(fj),
            "descriptive_vs_fixed_equiv": desc(fe),
        }
        verdicts[arm] = f"H10_D4J_{arm}_RULE_CONSISTENCY_SUPPORTED" if supported else f"H10_D4J_{arm}_RULE_CONSISTENCY_NOT_SUPPORTED"
        any_supported = any_supported or supported
    verdicts["overall"] = "H10_D4J_RL_RULE_CONSISTENCY_SUPPORTED" if any_supported else "H10_D4J_RL_RULE_CONSISTENCY_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_d4_jepa_rl_rule",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2444,
        "cumulative_learning_attempts": 2462, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic quadratic four-view D4 proxy, one width14 ArcJEPA2Net including predictor params,10 blocksx250=2500 updates/episode, four discrete task/JEPA/equivariance loss modes,15 meta-episodes per RL seed,3 fresh seeds, CPU PyTorch model vs MLP policy (9 parallel workers; per-run CPU timing), probe reward; verifier replays evaluation episodes from saved checkpoints but not meta-training trajectories; no theorem, language/KV-cache/circuit-sharing/scaled architecture/biological or broad H10/R11/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
