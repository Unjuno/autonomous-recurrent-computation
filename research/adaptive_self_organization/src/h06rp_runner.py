"""H06/R05/R12 replay-ratio sweep and RL over per-block replay ratio v1 runner (P2 test; 15 fresh runs)."""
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
from src.h16_sync_model import CoupledSyncARC, N_HIDDEN  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h06_replay_capacity_v1"
CONFIG_PATH = ROOT / "configs" / "h06_replay_capacity_v1.json"
MANIFEST_PATH = EXP_OUT / "h06rp_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_replay_capacity_v1"))
DATASET_PATH = ARCHIVE / "data" / "h06rp_dataset.npz"
VERSION = "h06_replay_capacity_v1"
RL_ARMS = ("REINFORCE",)
FIXED_ACTION = {"NO_REPLAY": 0, "BUFFER_64": 1, "BUFFER_256": 1, "BUFFER_1024": 1, "BUFFER_2048": 1, "B_WEIGHTED": 0}


class ActorCritic(nn.Module):
    def __init__(self, state_dim=7, hidden=32, n_actions=4):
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


def create_model(cfg, seed):
    torch.manual_seed(int(seed))
    return CoupledSyncARC(int(cfg["width"]), int(cfg["horizon"]), int(seed), sync=False, aux=False, read_steps=tuple(int(v) for v in cfg["read_steps"]), n_phase=4)


def nmse_out(pred, target, inv):
    return np.mean((pred - target) ** 2, axis=0) * inv


def forward_np(model, x_np):
    with torch.no_grad():
        pred, _ = model(torch.tensor(x_np, dtype=torch.float32))
    return pred.numpy().astype(np.float64)


def forward_intervene(model, x_np, neuron_ablate=None, temporal_boundary=None):
    from src.h10_arc_jepa_v2_model import phi as _phi
    x = torch.tensor(x_np, dtype=torch.float32)
    h = x
    outs = []
    with torch.no_grad():
        for step in range(1, model.horizon + 1):
            h = _phi(h @ model.W.T)
            if neuron_ablate is not None:
                h[:, neuron_ablate] = 0.0
            if temporal_boundary is not None and step == temporal_boundary:
                h[:, :N_HIDDEN] = 0.0
            if step in model.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return torch.stack(outs, dim=1).numpy().astype(np.float64)


def entropy_eff(pos):
    s = float(pos.sum())
    if s <= 0:
        return 0.0, 0.0
    q = pos / s
    nz = q[q > 0]
    return float(np.exp(-np.sum(nz * np.log(nz)))), float(q.max())


def diagnostics(model, arrays, inv):
    profs, tops, effs, paths = [], [], [], []
    for task in ("taskA", "taskB"):
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = nmse_out(forward_intervene(model, x_val), y_val, inv[task])
        I = np.empty((N_HIDDEN, 3))
        for j in range(N_HIDDEN):
            I[j] = nmse_out(forward_intervene(model, x_val, neuron_ablate=j), y_val, inv[task]) - base
        pos = np.maximum(I.mean(axis=1), 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(N_HIDDEN)
        eff, _ = entropy_eff(pos)
        profs.append(prof)
        tops.append(set(int(j) for j in np.argsort(-prof)[:4]))
        effs.append(float(eff))
        T = np.empty(5)
        for b in range(1, 6):
            T[b - 1] = float(np.mean(nmse_out(forward_intervene(model, x_val, temporal_boundary=b), y_val, inv[task]) - base))
        eff_paths, _ = entropy_eff(np.maximum(T, 0.0))
        paths.append(float(eff_paths))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    g = {}
    for task in ("taskA", "taskB"):
        pred, _ = model(torch.tensor(arrays[f"x_train_{task}"], dtype=torch.float32))
        loss = (((pred - torch.tensor(arrays[f"y_{task}_train"], dtype=torch.float32)) ** 2) * torch.tensor(inv[task], dtype=torch.float32)).mean()
        g[task] = torch.autograd.grad(loss, model.W)[0].detach().numpy().astype(np.float64).copy()
    cos_ab = float(np.dot(g["taskA"].ravel(), g["taskB"].ravel()) / (np.linalg.norm(g["taskA"]) * np.linalg.norm(g["taskB"])))
    ua = np.linalg.svd(g["taskA"], full_matrices=False)[0][:, :4]
    ub = np.linalg.svd(g["taskB"], full_matrices=False)[0][:, :4]
    sv = np.linalg.svd(ua.T @ ub, compute_uv=False)
    min_angle = float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0))))
    proj_b = float(np.linalg.norm(ua.T @ g["taskB"]) / np.linalg.norm(g["taskB"]))
    w = model.W.detach().numpy().astype(np.float64)
    p = np.linalg.svd(w, compute_uv=False)
    pp = p * p / max(float(np.sum(p * p)), 1e-300)
    nz = pp[pp > 0]
    return {
        "cos_AB": cos_ab, "min_principal_angle_deg": min_angle, "proj_B_on_UA4": proj_b,
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1],
        "effective_temporal_paths_A": paths[0], "effective_temporal_paths_B": paths[1],
        "w_l1_mass": float(np.mean(np.abs(w))),
        "effective_rank_w": float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0,
    }


def run_rollout(cfg, arrays, arm, init_seed, rng_seed, policy=None, mode="eval"):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    ratios = [int(v) for v in cfg["ratios"]]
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

    for _ in range(int(cfg["phase1_updates"])):
        gw, gc = task_grad("taskA")
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    qA, qB, _ = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
    trace = []
    if mode == "eval":
        trace.append({"block": 0, "qA": qA, "qB": qB})
    transitions, actions = [], []
    prev_action = None
    for block in range(blocks):
        state = state_vec(qA, qB, block, blocks, prev_action)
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
        r = ratios[int(action)]
        j_before = 0.5 * (qA + qB)
        for _ in range(upb):
            gwB, gcB = task_grad("taskB")
            gw, gc = gwB.copy(), gcB.copy()
            if arm == "B_WEIGHTED":
                gwA, gcA = task_grad("taskA")
                gw = (gwA + 2.0 * gwB) / 3.0
                gc = (gcA + 2.0 * gcB) / 3.0
                w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
            else:
                buf = int(arm.split("_")[1]) if arm.startswith("BUFFER_") else len(xtrA)
                for _ in range(r):
                    idxA = rng.integers(0, buf, batch)
                    _, gwA, gcA = kernel_loss_grad(xtrA[torch.from_numpy(idxA)], ytrA[torch.from_numpy(idxA)], w, c, horizon, (1, 3, 5), inv["taskA"], "A2", compute_grad_c=True)
                    gw = gw + gwA
                    gc = gc + gcA
                w, c = adaptive_adam(w, c, opt, gw / (1 + r), gc / (1 + r), lr, clip)
        qA2, qB2, _ = probe_losses3(w, c, arrays["x_probe"], arrays["y_probe"], inv, cfg)
        j_after = 0.5 * (qA2 + qB2)
        reward = float(math.log((j_before + 1e-6) / (j_after + 1e-6)))
        if mode == "meta":
            transitions.append({
                "state": state, "next_state": state_vec(qA2, qB2, block + 1, blocks, action),
                "action": int(action), "reward": reward, "done": bool(block == blocks - 1), "logp": float(logp),
            })
        else:
            trace.append({"block": block + 1, "qA": qA2, "qB": qB2})
        prev_action = action
        qA, qB = qA2, qB2
    return {"w": w, "c": c, "actions": actions, "trace": trace, "transitions": transitions}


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


def probe_losses3(w, c, x_probe, y_probe, inv, cfg):
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    out = []
    for tid, task in enumerate(("taskA", "taskB")):
        pred = kernel_forward(x_probe[tid], w, c, horizon, "A2")
        nm = nmse_outputs(pred, y_probe[task], inv[task], active)
        out.append(float(np.mean(nm)))
    return out[0], out[1], 0.0


def nmse_outputs(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def state_vec(qA, qB, block, blocks, prev_action):
    onehot = np.zeros(4, dtype=np.float64)
    if prev_action is not None:
        onehot[int(prev_action)] = 1.0
    return np.concatenate([
        np.array([math.log1p(qA), math.log1p(qB), block / float(blocks)], dtype=np.float64),
        onehot,
    ])


def train_meta_policy(cfg, seed, arrays):
    policy = ActorCritic(7, int(cfg["policy_hidden"]), 4)
    torch.manual_seed(int(seed))
    for m in policy.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    opt = torch.optim.Adam(policy.parameters(), lr=float(cfg["policy_lr"]))
    gamma, entropy_coef = float(cfg["gamma"]), float(cfg["entropy_coef"])
    episodes = int(cfg["episodes"])
    episode_returns = []
    baseline = 0.0
    for ep in range(episodes):
        meta_seed = int(seed) + 100000 + ep * 101
        roll = run_rollout(cfg, arrays, "REINFORCE", meta_seed, meta_seed + 900000, policy=policy, mode="meta")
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
        adv_t = torch.tensor(np.array(G) - baseline, dtype=torch.float32)
        loss = -(logp * adv_t).mean() - entropy_coef * entropy
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        baseline = 0.9 * baseline + 0.1 * ep_returns
    return policy, episode_returns


from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402


def run_one(task):
    arm, seed0 = task
    seed = int(seed0)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            x = np.zeros((len(data[f"raw_{split}"]), width))
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
            arrays[f"x_{split}_{task_name}"] = x
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in ("taskA", "taskB")}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in ("taskA", "taskB")}
    arrays["x_probe"] = [arrays[f"x_probe_{t}"] for t in ("taskA", "taskB")]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in ("taskA", "taskB")}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB")}
    rid = f"H06RP_{arm}_s{seed}"
    wall0, cpu0 = time.perf_counter(), time.process_time()
    policy = None
    episode_returns = None
    policy_rel = None
    policy_sha = None
    if arm in RL_ARMS:
        policy, episode_returns = train_meta_policy(cfg, seed, arrays)
        policy.eval()
        policy_path = ARCHIVE / "checkpoints" / f"{rid}_policy.pt"
        torch.save(policy.state_dict(), policy_path)
        policy_rel = f"checkpoints/{policy_path.name}"
        policy_sha = raw_hash(policy_path)
    roll = run_rollout(cfg, arrays, arm, seed, seed + 900000, policy=policy, mode="eval")
    w, c = roll["w"], roll["c"]
    final_by_task = {}
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            raw_x = arrays[f"x_{split}_{task_name}"]
            nm = nmse_outputs(kernel_forward(raw_x, w, c, int(cfg["horizon"]), "A2"), arrays[f"y_{task_name}_{split}"], arrays["inv"][task_name], tuple(int(v) for v in cfg["active_times"]))
            tag = "val" if split == "validation" else "test"
            final_by_task.setdefault(task_name, {})
            final_by_task[task_name][f"{tag}_nmse"] = [float(v) for v in nm]
            final_by_task[task_name][f"{tag}_mean"] = float(np.mean(nm))
            final_by_task[task_name][f"{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
    combined = 0.5 * (final_by_task["taskA"]["test_mean"] + final_by_task["taskB"]["test_mean"])
    both_pass = bool(final_by_task["taskA"]["test_pass"] and final_by_task["taskB"]["test_pass"])
    torch.manual_seed(seed)
    model = create_model(cfg, seed)
    with torch.no_grad():
        model.W.copy_(torch.tensor(w, dtype=torch.float32))
    diag = diagnostics(model, arrays, arrays["inv"])
    ck = ARCHIVE / "checkpoints" / f"{rid}_model.npz"
    np.savez_compressed(ck, w=w, c=c, update=np.array(int(cfg["phase1_updates"]) + int(cfg["phase2_updates"]), dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    return {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]),
        "phase1_updates": int(cfg["phase1_updates"]), "phase2_updates": int(cfg["phase2_updates"]),
        "updates_total": int(cfg["phase1_updates"]) + int(cfg["phase2_updates"]),
        "episodes": int(cfg["episodes"]) if arm in RL_ARMS else 0,
        "params": int(w.size + c.size),
        "final_by_task": final_by_task,
        "final_combined_test_mean": float(combined), "both_tasks_test_pass": both_pass,
        "task_test_pass_count": int(final_by_task["taskA"]["test_pass"]) + int(final_by_task["taskB"]["test_pass"]),
        "diagnostics": diag,
        "eval_action_sequence": [int(a) for a in roll["actions"]],
        "eval_probe_trace": roll["trace"],
        "episode_returns": episode_returns,
        "cpu_seconds": cpu, "wall_seconds": wall,
        "model_checkpoint": f"checkpoints/{ck.name}", "model_checkpoint_sha256": raw_hash(ck),
        "policy_checkpoint": policy_rel, "policy_checkpoint_sha256": policy_sha,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }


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
            fb = rec["final_by_task"]
            print(f"[{len(results)}/{len(tasks)}] {rec['run_id']} passA={fb['taskA']['test_pass']} passB={fb['taskB']['test_pass']} A={fb['taskA']['test_mean']:.4e} B={fb['taskB']['test_mean']:.4e} combined={rec['final_combined_test_mean']:.4e} actions={rec['eval_action_sequence']} cpu={rec['cpu_seconds']:.2f}s", flush=True)
    records = [results[f"H06RP_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "arm", "seed", "task_test_pass_count", "both_tasks_test_pass", "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "combined_test_mean", "cos_AB", "min_principal_angle_deg", "proj_B_on_UA4", "profile_overlap_A_vs_B", "top4_jaccard_A_vs_B", "effective_neurons_A", "effective_neurons_B", "effective_temporal_paths_A", "effective_temporal_paths_B", "w_l1_mass", "effective_rank_w", "eval_action_sequence", "params", "cpu_seconds", "model_checkpoint", "model_checkpoint_sha256", "policy_checkpoint", "policy_checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb, dg = r["final_by_task"], r["diagnostics"]
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_test_pass_count": r["task_test_pass_count"], "both_tasks_test_pass": r["both_tasks_test_pass"],
                "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"],
                "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "cos_AB": dg["cos_AB"], "min_principal_angle_deg": dg["min_principal_angle_deg"], "proj_B_on_UA4": dg["proj_B_on_UA4"],
                "profile_overlap_A_vs_B": dg["profile_overlap_A_vs_B"], "top4_jaccard_A_vs_B": dg["top4_jaccard_A_vs_B"],
                "effective_neurons_A": dg["effective_neurons_A"], "effective_neurons_B": dg["effective_neurons_B"],
                "effective_temporal_paths_A": dg["effective_temporal_paths_A"], "effective_temporal_paths_B": dg["effective_temporal_paths_B"],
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
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "both_tasks_pass_count": int(sum(r["both_tasks_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "median_cos_AB": med(lambda r: r["diagnostics"]["cos_AB"]),
            "median_min_principal_angle_deg": med(lambda r: r["diagnostics"]["min_principal_angle_deg"]),
            "median_profile_overlap_A_vs_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "action_sequences_by_seed": {str(r["seed"]): r["eval_action_sequence"] for r in rs},
            "params": int(rs[0]["params"]), "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    base = summary["NO_REPLAY"]
    criteria = {}
    for arm in cfg["arms"]:
        if arm == "NO_REPLAY":
            continue
        a = summary[arm]
        ret = bool(a["median_A_test_mean"] < base["median_A_test_mean"] and a["A_test_pass_count"] >= base["A_test_pass_count"])
        acq = bool(a["median_B_test_mean"] <= base["median_B_test_mean"] and a["B_test_pass_count"] >= base["B_test_pass_count"])
        comp = bool(a["both_tasks_pass_count"] >= base["both_tasks_pass_count"] and a["median_combined_test_mean"] < base["median_combined_test_mean"])
        criteria[arm] = {"retention_improved": ret, "acquisition_preserved": acq, "composite_improved": comp, "arm_supported": bool(ret and acq and comp)}
    bufs = ("BUFFER_64", "BUFFER_256", "BUFFER_1024", "BUFFER_2048")
    buffer_monotone = bool(all(summary[bufs[i]]["median_A_test_mean"] >= summary[bufs[i + 1]]["median_A_test_mean"] for i in range(3)))
    capacity_matters = bool(criteria["BUFFER_2048"]["arm_supported"] and summary["BUFFER_2048"]["median_combined_test_mean"] < summary["BUFFER_64"]["median_combined_test_mean"])
    b_weighted_better = bool(summary["B_WEIGHTED"]["median_combined_test_mean"] < summary["BUFFER_2048"]["median_combined_test_mean"])
    verdicts = {arm: ("H06RP_" + arm + ("_SUPPORTED" if criteria[arm]["arm_supported"] else "_NOT_SUPPORTED")) for arm in criteria}
    verdicts["buffer_monotone"] = "H06_BUFFER_CAPACITY_MONOTONE" if buffer_monotone else "H06_BUFFER_CAPACITY_NOT_MONOTONE"
    verdicts["capacity_matters"] = "H06_BUFFER_CAPACITY_MATTERS" if capacity_matters else "H06_BUFFER_CAPACITY_NO_EFFECT"
    verdicts["b_weighted_better"] = "H06_B_WEIGHTED_BETTER" if b_weighted_better else "H06_B_WEIGHTED_NOT_BETTER"
    verdicts["overall"] = "H06_REPLAY_CAPACITY_V1_SUPPORTED" if capacity_matters else "H06_REPLAY_CAPACITY_V1_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_replay_ratio_test",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 2902,
        "cumulative_learning_attempts": 2920, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196-param W, Phase1 3000 + Phase2 10 blocksx250 =5500 updates, ratio sweep {0,1,2,4},50 meta-episodes for one RL seed set,5 armsx3 fresh seeds,6 parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics from checkpoints but not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
