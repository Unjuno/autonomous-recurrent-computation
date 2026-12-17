"""H11/R14/R15 story-QA RL policy optimization runner (15 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h11_story_rl_model import StoryTransformerRL  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h11_story_rl_v1"
CONFIG_PATH = ROOT / "configs" / "h11_story_rl_v1.json"
MANIFEST_PATH = EXP_OUT / "h11srl_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_story_rl_v1"))
VERSION = "h11_story_rl_v1"


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def metrics_from_tokens(model, tokens_np, target_np):
    model.eval()
    with torch.no_grad():
        logits_t = model(torch.tensor(tokens_np, dtype=torch.long))
        logits = logits_t.numpy().astype(np.float64)
        ce = float(F.cross_entropy(logits_t, torch.tensor(target_np, dtype=torch.long), reduction="mean").item())
    acc = float(np.mean(logits.argmax(axis=1) == target_np))
    model.train()
    return acc, ce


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
    train_tok = data["train_tokens"]
    train_tgt = data["train_target"]
    val_tok = data["val_tokens"]
    val_tgt = data["val_target"]
    vocab = int(cfg["vocab"])
    upd, batch, lr, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    clip = float(cfg["clip"])
    ent_coef = float(cfg["entropy_coef"])
    ppo_epochs = int(cfg["ppo_epochs"])
    ppo_clip = float(cfg["ppo_clip"])
    hybrid_ce = int(cfg["hybrid_ce_updates"])
    base_ema = float(cfg["baseline_ema"])
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["arms"]) * len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for seed0 in cfg["model_seeds"]:
            seed = int(seed0)
            rid = f"H11SRL_{arm}_s{seed}"
            wall0, cpu0 = time.perf_counter(), time.process_time()
            torch.manual_seed(seed)
            model = StoryTransformerRL(vocab, 4, int(cfg["d_model"]), int(cfg["nhead"]), int(cfg["ff"]), int(cfg["nlayers"]), int(cfg["max_rel"]))
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            rng = np.random.default_rng(seed + 900000)
            hist = []
            baseline = 0.25
            va, vc = metrics_from_tokens(model, val_tok, val_tgt)
            hist.append({"update": 0, "val_acc": va, "val_ce": vc, "val_pass": bool(va >= gate)})
            for step in range(1, upd + 1):
                idx = rng.integers(0, len(train_tok), batch)
                xb = torch.tensor(train_tok[idx], dtype=torch.long)
                yb = torch.tensor(train_tgt[idx], dtype=torch.long)
                opt.zero_grad()
                mode = arm
                if arm == "CE_A2C_HYBRID":
                    mode = "SUPERVISED_CE" if step <= hybrid_ce else "A2C"
                if mode == "SUPERVISED_CE":
                    logits = model(xb)
                    loss = F.cross_entropy(logits, yb, reduction="mean")
                elif mode == "REINFORCE":
                    logits = model(xb)
                    dist = torch.distributions.Categorical(logits=logits)
                    actions = dist.sample()
                    logp = dist.log_prob(actions)
                    entropy = dist.entropy().mean()
                    rewards = (actions == yb).float()
                    adv = rewards - baseline
                    loss = -(logp * adv).mean() - ent_coef * entropy
                    baseline = base_ema * baseline + (1.0 - base_ema) * float(rewards.mean().item())
                elif mode == "A2C":
                    logits, value = model.forward_both(xb)
                    dist = torch.distributions.Categorical(logits=logits)
                    actions = dist.sample()
                    logp = dist.log_prob(actions)
                    entropy = dist.entropy().mean()
                    rewards = (actions == yb).float()
                    adv = rewards - value.detach()
                    actor_loss = -(logp * adv).mean() - ent_coef * entropy
                    critic_loss = 0.5 * ((value - rewards) ** 2).mean()
                    loss = actor_loss + 0.5 * critic_loss
                else:  # PPO
                    with torch.no_grad():
                        logits_old, value_old = model.forward_both(xb)
                        dist_old = torch.distributions.Categorical(logits=logits_old)
                        actions = dist_old.sample()
                        old_logp = dist_old.log_prob(actions)
                        rewards = (actions == yb).float()
                        old_adv = rewards - value_old
                    for _ in range(ppo_epochs):
                        opt.zero_grad()
                        logits, value = model.forward_both(xb)
                        dist = torch.distributions.Categorical(logits=logits)
                        logp = dist.log_prob(actions)
                        entropy = dist.entropy().mean()
                        ratio = torch.exp(logp - old_logp)
                        actor_loss = -torch.min(ratio * old_adv, torch.clamp(ratio, 1.0 - ppo_clip, 1.0 + ppo_clip) * old_adv).mean() - ent_coef * entropy
                        critic_loss = 0.5 * ((value - rewards) ** 2).mean()
                        loss = actor_loss + 0.5 * critic_loss
                        if not torch.isfinite(loss):
                            raise FloatingPointError("non-finite PPO loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                        opt.step()
                if mode != "PPO":
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                    opt.step()
                if step % ev == 0:
                    va, vc = metrics_from_tokens(model, val_tok, val_tgt)
                    hist.append({"update": step, "val_acc": va, "val_ce": vc, "val_pass": bool(va >= gate)})
            va, vc = metrics_from_tokens(model, val_tok, val_tgt)
            test = {}
            for k in cfg["test_ks"]:
                acc, ce = metrics_from_tokens(model, data[f"test_tokens_{k}"], data[f"test_target_{k}"])
                test[str(k)] = {"acc": acc, "ce": ce}
            ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
            torch.save(model.state_dict(), ck)
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            params = int(sum(p.numel() for p in model.parameters()))
            rec = {
                "run_id": rid, "version": VERSION, "model": "TF2L_D16", "training_algorithm": arm,
                "seed": seed, "vocab": vocab, "status": "ok", "updates": upd, "params": params,
                "final_val_acc": va, "final_val_ce": vc, "final_val_pass": bool(va >= gate),
                "final_test": test, "history": hist, "cpu_seconds": cpu, "wall_seconds": wall,
                "checkpoint": f"checkpoints/{rid}.pt", "checkpoint_sha256": raw_hash(ck),
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_acc={va:.3f} val_ce={vc:.3f} test_acc=" + ",".join(f"k{k}:{test[str(k)]['acc']:.3f}" for k in cfg["test_ks"]) + f" cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "training_algorithm", "seed", "final_val_acc", "final_val_ce", "final_val_pass"] + [f"acc_k{k}" for k in cfg["test_ks"]] + ["params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r[k] for k in ["run_id", "training_algorithm", "seed", "final_val_acc", "final_val_ce", "final_val_pass", "params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]}
            for k in cfg["test_ks"]:
                row[f"acc_k{k}"] = r["final_test"][str(k)]["acc"]
            wr.writerow(row)
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["training_algorithm"] == arm]
        summary[arm] = {
            "n": len(rs),
            "val_pass_count": int(sum(r["final_val_acc"] >= gate for r in rs)),
            "median_final_val_acc": float(statistics.median([r["final_val_acc"] for r in rs])),
            "median_final_val_ce": float(statistics.median([r["final_val_ce"] for r in rs])),
            "median_test_accuracy": {str(k): float(statistics.median([r["final_test"][str(k)]["acc"] for r in rs])) for k in cfg["test_ks"]},
            "median_test_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["ce"] for r in rs])) for k in cfg["test_ks"]},
            "params": int(rs[0]["params"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    model_verdicts = {}
    for arm in cfg["arms"]:
        s = summary[arm]
        learned = bool(s["val_pass_count"] == 3)
        meets = bool(learned and all(s["median_test_accuracy"][k] >= float(v) for k, v in cfg["thresholds"].items()))
        model_verdicts[arm] = "SUPPORTED" if meets else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
    scratch_ok = any(model_verdicts[a] == "SUPPORTED" for a in ("REINFORCE", "A2C", "PPO"))
    any_ok = any(model_verdicts[a] == "SUPPORTED" for a in ("REINFORCE", "A2C", "PPO", "CE_A2C_HYBRID"))
    verdicts = {
        "H11_STORY_RL_SCRATCH": "H11_STORY_RL_SCRATCH_SUPPORTED" if scratch_ok else "H11_STORY_RL_SCRATCH_NOT_SUPPORTED",
        "overall": "H11_STORY_RL_SUPPORTED" if any_ok else "H11_STORY_RL_NOT_SUPPORTED",
    }
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_story_qa_rl_policy_optimization",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 15, "prior_learning_attempts": 2015,
        "cumulative_learning_attempts": 2030, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "model_verdicts": model_verdicts, "verdicts": verdicts,
        "limits": "Synthetic13-token latest-location story-QA toy,4 persons/places, trainL20/testL20/28/36, one minimal2-layer Transformer d16,3 fresh seeds,6000 updates, single lr0.003,batch64, one-sample-per-example policy-gradient algorithms, CPU only; not full PPO/GAE/RLHF, natural language, open-domain semantics/reasoning, scaled LLM, wall-clock efficiency or broad H11/R14/R15/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "model_verdicts": model_verdicts, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
