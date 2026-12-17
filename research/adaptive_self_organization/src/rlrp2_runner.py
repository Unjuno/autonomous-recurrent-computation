"""3-teacher RL reward-provision meta-optimization runner v2 (REINFORCE/A2C/PPO vs baselines, 15 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT = ROOT / "experiments" / "rl_reward_provision_v2"
CONFIG_PATH = ROOT / "configs" / "rl_reward_provision_v2.json"
MANIFEST_PATH = EXP_OUT / "rlrp2_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_rl_reward_provision_v2"))
VERSION = "rl_reward_provision_v2"
HORIZON_DEFAULT = 6
N_TEACHERS = 3
ACTIONS = [(t0, t1, t2) for t0 in range(6) for t1 in range(6) for t2 in range(6) if len({t0, t1, t2}) == 3]
ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}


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


class ActorCritic(nn.Module):
    def __init__(self, state_dim=19, hidden=32, n_actions=120):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def logits(self, s):
        return self.actor(self.shared(s))

    def value(self, s):
        return self.critic(self.shared(s)).squeeze(-1)


def cost_matrix(pred, y, inv):
    diff = pred[:, None, :] - y[:, :, None]
    return np.mean(diff * diff, axis=0) * inv[:, None]


def probe_objective(cost):
    return float(np.mean(np.min(cost, axis=1)))


def assignment_score(cost, action):
    return float(np.mean([cost[k, action[k]] for k in range(N_TEACHERS)]))


def best_assignment(cost):
    vals = [assignment_score(cost, a) for a in ACTIONS]
    return int(np.argmin(vals))


def state_vec(cost, block_idx, blocks):
    return np.concatenate([np.log1p(cost).reshape(-1), np.array([block_idx / max(blocks - 1, 1)], dtype=np.float64)])


def greedy_action_from_policy(policy, state):
    with torch.no_grad():
        logits = policy.logits(torch.tensor(state, dtype=torch.float32))
        return int(torch.argmax(logits).item())


def sample_action_from_policy(policy, state):
    with torch.no_grad():
        logits = policy.logits(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item())


def collect_episode(x_tr, y_tr, x_probe, y_probe, inv, cfg, init_seed, rng_seed, action_selector, collect_full=True):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    blocks, upb, batch, lr, clip = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    w = initial_w(width, init_seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(rng_seed)
    actions_order = []
    probe_scores = []
    transitions = []
    for block in range(blocks):
        cost_before = cost_matrix(kernel_forward(x_probe, w, c, horizon, "A2"), y_probe, inv)
        s = state_vec(cost_before, block, blocks)
        a, logp = action_selector(policy=None, s=s, block=block, cost_before=cost_before)
        actions_order.append(int(a))
        j_before = probe_objective(cost_before)
        times = ACTIONS[a]
        for _ in range(upb):
            idx = rng.integers(0, len(x_tr), batch)
            loss, gw, gc = kernel_loss_grad(x_tr[idx], y_tr[idx], w, c, horizon, times, inv, "A2", compute_grad_c=True)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite loss")
            w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                raise FloatingPointError("non-finite params")
        cost_after = cost_matrix(kernel_forward(x_probe, w, c, horizon, "A2"), y_probe, inv)
        j_after = probe_objective(cost_after)
        r = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
        probe_scores.append(j_after)
        if collect_full:
            s_next = state_vec(cost_after, block + 1, blocks)
            transitions.append({"state": s, "next_state": s_next, "action": int(a), "reward": r, "done": bool(block == blocks - 1), "logp": float(logp if logp is not None else 0.0)})
    return w, c, actions_order, probe_scores, transitions


def calibrate(w, c, data, inv, cfg):
    width, horizon, gate = int(cfg["width"]), int(cfg["horizon"]), float(cfg["gate"])
    x_va = embed(data["raw_validation"], width)
    x_te = embed(data["raw_test"], width)
    cv = cost_matrix(kernel_forward(x_va, w, c, horizon, "A2"), data["targets_validation"], inv)
    ct = cost_matrix(kernel_forward(x_te, w, c, horizon, "A2"), data["targets_test"], inv)
    a = best_assignment(cv)
    times = list(ACTIONS[a])
    vv = [float(cv[k, times[k]]) for k in range(N_TEACHERS)]
    tt = [float(ct[k, times[k]]) for k in range(N_TEACHERS)]
    return {
        "selected_action": int(a), "selected_times": [int(v) for v in times],
        "final_val_nmse_selected": vv, "final_test_nmse_selected": tt,
        "final_val_mean": float(np.mean(vv)), "final_test_mean": float(np.mean(tt)),
        "final_val_pass": bool(np.all(np.array(vv) <= gate)), "final_test_pass": bool(np.all(np.array(tt) <= gate)),
    }


def make_selector(arm, policy, cfg, greedy=True):
    fixed_idx = ACTION_TO_IDX[tuple(int(v) for v in cfg["fixed_times"])]
    trained_policy = policy

    def selector(policy=None, s=None, block=None, cost_before=None):
        if arm == "FIXED_TIMES":
            return fixed_idx, None
        if arm == "GREEDY_PROBE":
            return best_assignment(cost_before), None
        if greedy:
            return greedy_action_from_policy(trained_policy, s), None
        return sample_action_from_policy(trained_policy, s)
    return selector


def train_meta_policy(arm, cfg, seed, x_tr, y_tr, x_probe, y_probe, inv, device="cpu"):
    state_dim = int(cfg["n_teachers"]) * int(cfg["horizon"]) + 1
    policy = ActorCritic(state_dim, int(cfg["policy_hidden"]), len(ACTIONS)).to(device)
    torch.manual_seed(int(seed))
    # reinitialize parameters after seed deterministically
    for m in policy.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    if arm == "REINFORCE":
        params = list(policy.shared.parameters()) + list(policy.actor.parameters())
    else:
        params = list(policy.parameters())
    opt = torch.optim.Adam(params, lr=float(cfg["policy_lr"]))
    gamma = float(cfg["gamma"])
    entropy_coef = float(cfg["entropy_coef"])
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
        with torch.no_grad():
            sel = lambda s: sample_action_from_policy(policy, s)
            w, c, _, _, trans = collect_episode(x_tr, y_tr, x_probe, y_probe, inv, cfg, meta_seed, meta_seed + 900000, lambda policy=None, s=None, block=None, cost_before=None: sel(s), collect_full=True)
        rewards = [t["reward"] for t in trans]
        G = [0.0] * len(rewards)
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = rewards[t] + gamma * running
            G[t] = running
        ep_returns = float(sum(rewards))
        episode_returns.append(ep_returns)
        # actual final probe is recoverable from rewards? store directly by reusing last reward not needed; log final via next return separately below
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
            values = policy.value(states)
            with torch.no_grad():
                next_values = policy.value(next_states)
                rewards_t = torch.tensor(rewards, dtype=torch.float32)
                td = rewards_t + gamma * next_values * (1.0 - done) - values
            actor_loss = -(logp * td).mean()
            critic_loss = 0.5 * ((policy.value(states) - (torch.tensor(rewards, dtype=torch.float32) + gamma * next_values * (1.0 - done))) ** 2).mean()
            loss = actor_loss + 0.5 * critic_loss - entropy_coef * entropy
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        else:  # PPO
            ppo_ep_count += 1
            for t, ret in zip(trans, G):
                ppo_buf.append({**t, "return": float(ret)})
            if ppo_ep_count % int(cfg["ppo_episodes_per_update"]) == 0:
                update_ppo(ppo_buf)
                ppo_buf = []
    if arm == "PPO" and ppo_buf:
        update_ppo(ppo_buf)
    return policy, episode_returns


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in man["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / man["dataset"]["path"]
    if raw_hash(ds) != man["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    x_tr = embed(data["raw_train"], width)
    y_tr = data["targets_train"]
    x_probe = embed(data["raw_probe"], width)
    y_probe = data["targets_probe"]
    inv = 1.0 / y_tr.var(axis=0, ddof=0)
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["arms"]) * len(cfg["model_seeds"])
    def existing_valid(rid, arm):
        rp = ARCHIVE / "records" / f"{rid}.json"
        if rp.is_file():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            mc = ARCHIVE / rec.get("model_checkpoint", "")
            if rec.get("status") == "ok" and mc.is_file() and raw_hash(mc) == rec.get("model_checkpoint_sha256"):
                if arm in ("FIXED_TIMES", "GREEDY_PROBE"):
                    return rec
                pc = rec.get("policy_checkpoint")
                if pc and (ARCHIVE / pc).is_file() and raw_hash(ARCHIVE / pc) == rec.get("policy_checkpoint_sha256"):
                    return rec
        return None

    for arm in cfg["arms"]:
        for seed0 in cfg["model_seeds"]:
            seed = int(seed0)
            rid = f"RLRP2_{arm}_s{seed}"
            old = existing_valid(rid, arm)
            if old is not None:
                records.append(old)
                print(f"skip existing {rid}", flush=True)
                continue
            wall0, cpu0 = time.perf_counter(), time.process_time()
            if arm in ("FIXED_TIMES", "GREEDY_PROBE"):
                policy = None
                sel = make_selector(arm, None, cfg)
                w, c, eval_actions, eval_probe_scores, _ = collect_episode(x_tr, y_tr, x_probe, y_probe, inv, cfg, seed, seed + 900000, sel, collect_full=False)
                episode_returns = None
                policy_path = None
            else:
                torch.manual_seed(seed)
                policy, episode_returns = train_meta_policy(arm, cfg, seed, x_tr, y_tr, x_probe, y_probe, inv)
                policy.eval()
                sel = make_selector(arm, policy, cfg, greedy=True)
                w, c, eval_actions, eval_probe_scores, _ = collect_episode(x_tr, y_tr, x_probe, y_probe, inv, cfg, seed, seed + 900000, sel, collect_full=False)
                policy_path = f"checkpoints/{rid}_policy.pt"
                torch.save(policy.state_dict(), ARCHIVE / policy_path)
            metrics = calibrate(w, c, data, inv, cfg)
            ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
            np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["blocks"]) * int(cfg["updates_per_block"]), dtype=np.int64))
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            rec = {
                "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
                "width": width, "horizon": horizon, "blocks": int(cfg["blocks"]),
                "updates_per_block": int(cfg["updates_per_block"]), "updates_total": int(cfg["blocks"]) * int(cfg["updates_per_block"]),
                "episodes": int(cfg["episodes"]) if arm in ("REINFORCE", "A2C", "PPO") else 0,
                "params_model": int(w.size + c.size),
                "final_val_nmse_selected": metrics["final_val_nmse_selected"],
                "final_test_nmse_selected": metrics["final_test_nmse_selected"],
                "final_val_mean": metrics["final_val_mean"], "final_test_mean": metrics["final_test_mean"],
                "final_val_pass": metrics["final_val_pass"], "final_test_pass": metrics["final_test_pass"],
                "selected_action": metrics["selected_action"], "selected_times": metrics["selected_times"],
                "eval_action_sequence": [int(a) for a in eval_actions],
                "eval_probe_scores": [float(v) for v in eval_probe_scores],
                "policy_episode_returns": episode_returns,
                "cpu_seconds": cpu, "wall_seconds": wall,
                "model_checkpoint": f"checkpoints/{rid}_model.npz",
                "model_checkpoint_sha256": raw_hash(ck),
                "policy_checkpoint": policy_path,
                "policy_checkpoint_sha256": raw_hash(ARCHIVE / policy_path) if policy_path else None,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} test_pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.4e} sel={rec['selected_times']} cpu={cpu:.2f}s", flush=True)
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["run_id", "arm", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "selected_times", "params_model", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256", "policy_checkpoint", "policy_checkpoint_sha256"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields}
            row["selected_times"] = ",".join(str(x) for x in r["selected_times"])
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
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_rl_reward_provision_meta_optimization",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 15, "prior_learning_attempts": 2030,
        "cumulative_learning_attempts": 2045, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts, "records": records,
        "limits": "Synthetic three-teacher polynomial probe task, one width14 K1 A2, 10 blocksx200 updates=2000 updates per model, 120 discrete assignments,50 meta-training episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no universal reward-optimizer, large-scale ARC, language, circuit-sharing, theorem or final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
