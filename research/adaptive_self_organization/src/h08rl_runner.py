"""H08/R07 RL-scheduled multi-task basis pretraining and held-out transfer v5 runner (18 fresh runs)."""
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
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h08_rl_basis_transfer_v5"
CONFIG_PATH = ROOT / "configs" / "h08_rl_basis_transfer_v5.json"
MANIFEST_PATH = EXP_OUT / "h08rl_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_rl_basis_transfer_v5"))
VERSION = "h08_rl_basis_transfer_v5"
PRETRAIN_TASKS = ("P_task1", "P_task2")
ALL_TASKS = ("P_task1", "P_task2", "P_task3")
N_ACTIONS = 3


class ActorCritic(nn.Module):
    def __init__(self, state_dim=6, hidden=32, n_actions=3):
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


def nmse_outputs(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def probe_losses(w, c, x_probe, y_probe, inv, cfg):
    horizon, active = int(cfg["horizon"]), tuple(int(v) for v in cfg["active_times"])
    out = []
    for tid, task in enumerate(PRETRAIN_TASKS):
        nm = nmse_outputs(kernel_forward(x_probe[tid], w, c, horizon, "A2"), y_probe[task], inv[task], active)
        out.append(float(np.mean(nm)))
    return out[0], out[1]


def state_vec(la, lb, block, blocks, prev_action):
    onehot = np.zeros(3, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([np.array([math.log1p(la), math.log1p(lb), block / max(blocks - 1, 1)], dtype=np.float64), onehot])


def greedy_action(policy, state):
    with torch.no_grad():
        logits = policy.logits(torch.tensor(state, dtype=torch.float32))
        return int(torch.argmax(logits).item())


def sample_action(policy, state):
    with torch.no_grad():
        logits = policy.logits(torch.tensor(state, dtype=torch.float32))
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item())


def run_pretrain_episode(x_tr, x_probe, y_tr, y_probe, inv, cfg, init_seed, rng_seed, action_selector, collect_full=True):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    blocks, upb, batch, lr, clip = int(cfg["blocks"]), int(cfg["updates_per_block"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    active = tuple(int(v) for v in cfg["active_times"])
    w = initial_w(width, init_seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(rng_seed)
    actions_order = []
    probe_scores = []
    transitions = []
    prev_action = None
    for block in range(blocks):
        la, lb = probe_losses(w, c, x_probe, y_probe, inv, cfg)
        s = state_vec(la, lb, block, blocks, prev_action)
        a, logp = action_selector(s=s, block=block, loss_a=la, loss_b=lb)
        actions_order.append(int(a))
        j_before = 0.5 * (la + lb)
        for _ in range(upb):
            if a == 0:
                idx = rng.integers(0, len(x_tr["P_task1"]), batch)
                loss, gw, gc = kernel_loss_grad(x_tr["P_task1"][idx], y_tr["P_task1"][idx], w, c, horizon, active, inv["P_task1"], "A2", compute_grad_c=True)
            elif a == 1:
                idx = rng.integers(0, len(x_tr["P_task2"]), batch)
                loss, gw, gc = kernel_loss_grad(x_tr["P_task2"][idx], y_tr["P_task2"][idx], w, c, horizon, active, inv["P_task2"], "A2", compute_grad_c=True)
            else:
                idxa = rng.integers(0, len(x_tr["P_task1"]), batch)
                idxb = rng.integers(0, len(x_tr["P_task2"]), batch)
                _, gwa, gca = kernel_loss_grad(x_tr["P_task1"][idxa], y_tr["P_task1"][idxa], w, c, horizon, active, inv["P_task1"], "A2", compute_grad_c=True)
                loss, gwb, gcb = kernel_loss_grad(x_tr["P_task2"][idxb], y_tr["P_task2"][idxb], w, c, horizon, active, inv["P_task2"], "A2", compute_grad_c=True)
                gw = 0.5 * (gwa + gwb)
                gc = 0.5 * (gca + gcb)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite loss")
            w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                raise FloatingPointError("non-finite params")
        la2, lb2 = probe_losses(w, c, x_probe, y_probe, inv, cfg)
        j_after = 0.5 * (la2 + lb2)
        r = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
        probe_scores.append(j_after)
        if collect_full:
            s_next = state_vec(la2, lb2, block + 1, blocks, a)
            transitions.append({"state": s, "next_state": s_next, "action": int(a), "reward": r, "done": bool(block == blocks - 1), "logp": float(logp if logp is not None else 0.0)})
        prev_action = a
    return w, c, actions_order, probe_scores, transitions


def train_single_task(w, c, x_tr, y_tr, inv, cfg, updates, seed):
    width, horizon, active = int(cfg["width"]), int(cfg["horizon"]), tuple(int(v) for v in cfg["active_times"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(seed + 820000)
    for _ in range(updates):
        idx = rng.integers(0, len(x_tr), batch)
        loss, gw, gc = kernel_loss_grad(x_tr[idx], y_tr[idx], w, c, horizon, active, inv, "A2", compute_grad_c=True)
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    return w, c


def task_eval(w, c, raw_val, raw_test, y_val, y_test, inv, cfg, task_id):
    width, horizon, active, gate = int(cfg["width"]), int(cfg["horizon"]), tuple(int(v) for v in cfg["active_times"]), float(cfg["gate"])
    vv = [float(v) for v in nmse_outputs(kernel_forward(embed(raw_val, width, task_id), w, c, horizon, "A2"), y_val, inv, active)]
    tt = [float(v) for v in nmse_outputs(kernel_forward(embed(raw_test, width, task_id), w, c, horizon, "A2"), y_test, inv, active)]
    return {"val_nmse": vv, "test_nmse": tt, "val_mean": float(np.mean(vv)), "test_mean": float(np.mean(tt)), "val_pass": bool(np.all(np.array(vv) <= gate)), "test_pass": bool(np.all(np.array(tt) <= gate))}


def make_baseline_selector(arm):
    def selector(s=None, block=None, loss_a=None, loss_b=None):
        if arm == "JOINT":
            return 2, None
        if arm == "ALTERNATE":
            return (0 if block % 2 == 0 else 1), None
        raise ValueError(arm)
    return selector


def train_meta_policy(arm, cfg, seed, x_tr, y_tr, x_probe, y_probe, inv):
    policy = ActorCritic(6, int(cfg["policy_hidden"]), N_ACTIONS)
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
        with torch.no_grad():
            sel = lambda policy_unused=None, s=None, block=None, loss_a=None, loss_b=None: sample_action(policy, s)
            w, c, _, _, trans = run_pretrain_episode(x_tr, x_probe, y_tr, y_probe, inv, cfg, meta_seed, meta_seed + 900000, sel, collect_full=True)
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
    active = tuple(int(v) for v in cfg["active_times"])
    x_tr = {task: embed(data["raw_train"], width, tid) for tid, task in enumerate(ALL_TASKS)}
    y_tr = {task: data[f"{task}_train"] for task in ALL_TASKS}
    x_probe = [embed(data["raw_probe"], width, tid) for tid in range(2)]
    y_probe = {task: data[f"{task}_probe"] for task in PRETRAIN_TASKS}
    inv = {task: 1.0 / y_tr[task].var(axis=0, ddof=0) for task in ALL_TASKS}
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["arms"]) * len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for seed0 in cfg["model_seeds"]:
            seed = int(seed0)
            rid = f"H08RL_{arm}_s{seed}"
            wall0, cpu0 = time.perf_counter(), time.process_time()
            if arm == "SCRATCH":
                policy = None
                w = initial_w(width, seed)
                c = np.zeros((width, 8), dtype=np.float64)
                w, c = train_single_task(w, c, x_tr["P_task3"], y_tr["P_task3"], inv["P_task3"], cfg, int(cfg["updates_scratch"]), seed)
                pretrain_actions = []
                pretrain_probe_scores = []
                episode_returns = None
                policy_path = None
            else:
                torch.manual_seed(seed)
                if arm in ("JOINT", "ALTERNATE"):
                    policy = None
                    sel = make_baseline_selector(arm)
                    w, c, pretrain_actions, pretrain_probe_scores, _ = run_pretrain_episode(x_tr, x_probe, y_tr, y_probe, inv, cfg, seed, seed + 900000, sel, collect_full=False)
                    episode_returns = None
                else:
                    policy, episode_returns = train_meta_policy(arm, cfg, seed, x_tr, y_tr, x_probe, y_probe, inv)
                    policy.eval()
                    sel = lambda policy_unused=None, s=None, block=None, loss_a=None, loss_b=None: (greedy_action(policy, s), None)
                    w, c, pretrain_actions, pretrain_probe_scores, _ = run_pretrain_episode(x_tr, x_probe, y_tr, y_probe, inv, cfg, seed, seed + 900000, sel, collect_full=False)
                w, c = train_single_task(w, c, x_tr["P_task3"], y_tr["P_task3"], inv["P_task3"], cfg, int(cfg["updates_finetune"]), seed)
                policy_path = f"checkpoints/{rid}_policy.pt" if policy is not None else None
                if policy is not None:
                    torch.save(policy.state_dict(), ARCHIVE / policy_path)
            final_task3 = task_eval(w, c, data["raw_validation"], data["raw_test"], data["P_task3_validation"], data["P_task3_test"], inv["P_task3"], cfg, 2)
            retention = {}
            for tid, task in enumerate(PRETRAIN_TASKS):
                retention[task] = task_eval(w, c, data["raw_validation"], data["raw_test"], data[f"{task}_validation"], data[f"{task}_test"], inv[task], cfg, tid)
            ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
            np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["updates_finetune"]) if arm != "SCRATCH" else int(cfg["updates_scratch"]), dtype=np.int64))
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            rec = {
                "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
                "width": width, "horizon": horizon, "blocks": int(cfg["blocks"]),
                "updates_per_block": int(cfg["updates_per_block"]), "updates_total_final": int(cfg["updates_finetune"]) if arm != "SCRATCH" else int(cfg["updates_scratch"]),
                "episodes": int(cfg["episodes"]) if arm in ("REINFORCE", "A2C", "PPO") else 0,
                "params": int(w.size + c.size),
                "pretrain_actions": [int(a) for a in pretrain_actions],
                "pretrain_probe_scores": [float(v) for v in pretrain_probe_scores],
                "policy_episode_returns": episode_returns,
                "final_task3": final_task3,
                "retention": retention,
                "final_val_mean": final_task3["val_mean"], "final_test_mean": final_task3["test_mean"],
                "final_val_pass": final_task3["val_pass"], "final_test_pass": final_task3["test_pass"],
                "cpu_seconds": cpu, "wall_seconds": wall,
                "model_checkpoint": f"checkpoints/{rid}_model.npz", "model_checkpoint_sha256": raw_hash(ck),
                "policy_checkpoint": policy_path, "policy_checkpoint_sha256": raw_hash(ARCHIVE / policy_path) if policy_path else None,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} test_pass={rec['final_test_pass']} test_mean={rec['final_test_mean']:.4e} actions={rec['pretrain_actions']} cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "arm", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "pretrain_actions", "params", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256", "policy_checkpoint", "policy_checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields}
            row["pretrain_actions"] = ",".join(str(x) for x in r["pretrain_actions"])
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
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_h08_rl_pretrain_scheduling",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2060,
        "cumulative_learning_attempts": 2078, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts, "records": records,
        "limits": "Synthetic quadratic-basis3-task setting, one width14 K1 A2,10 pretrain blocksx200 updates+1,000 fine-tune,3-action scheduling MDP,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no unknown-primitive discovery/unnamed/independence/equivalence/circuit/language/theorem/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
