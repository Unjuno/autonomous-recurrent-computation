"""H11/R14/R15 two-hop relational QA discrete intermediate-token COT + RL/hybrid runner v1 (12 fresh runs)."""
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
import torch.nn.functional as F  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h11_story_model import StoryTransformerClassifier  # noqa: E402
from src.h11_cot_model import TwoHopCoTTransformer  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h11_relqa_cot_rl_v1"
CONFIG_PATH = ROOT / "configs" / "h11_relqa_cot_rl_v1.json"
MANIFEST_PATH = EXP_OUT / "h11cot_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_relqa_cot_rl_v1"))
DATASET_PATH = ARCHIVE / "data" / "h11cot_dataset.npz"
VERSION = "h11_relqa_cot_rl_v1"
RL_ARMS = ("RL_COT_PROCESS", "HYBRID_COT_RL")


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def create_model(arm, cfg, seed):
    torch.manual_seed(int(seed))
    vocab = int(cfg["vocab"])
    dm, nh, ff, nl, mr = int(cfg["d_model"]), int(cfg["nhead"]), int(cfg["ff"]), int(cfg["nlayers"]), int(cfg["max_rel"])
    if arm == "SUP_FINAL":
        return StoryTransformerClassifier(vocab, 4, dm, nh, ff, nl, mr)
    return TwoHopCoTTransformer(vocab, dm, nh, ff, nl, mr, 8)


def eval_model(model, tokens_np, mid_np, target_np, arm):
    model.eval()
    with torch.no_grad():
        th = torch.tensor(tokens_np, dtype=torch.long)
        yf = torch.tensor(target_np, dtype=torch.long)
        if arm == "SUP_FINAL":
            logits = model(th)
            final_ce = float(F.cross_entropy(logits, yf, reduction="mean").item())
            final_acc = float((logits.argmax(dim=1) == yf).float().mean().item())
            res = {"final_acc": final_acc, "final_ce": final_ce, "mid_acc": None, "mid_ce": None}
        else:
            mid_logits = model.forward_last(th)[:, :4]
            ym = torch.tensor(mid_np, dtype=torch.long)
            mid_ce = float(F.cross_entropy(mid_logits, ym, reduction="mean").item())
            mid_pred = mid_logits.argmax(dim=1)
            mid_acc = float((mid_pred == ym).float().mean().item())
            aug = torch.cat([th, mid_pred.unsqueeze(1)], dim=1)
            final_logits = model.forward_last(aug)[:, 4:8]
            final_ce = float(F.cross_entropy(final_logits, yf, reduction="mean").item())
            final_acc = float((final_logits.argmax(dim=1) == yf).float().mean().item())
            res = {"final_acc": final_acc, "final_ce": final_ce, "mid_acc": mid_acc, "mid_ce": mid_ce}
    model.train()
    return res


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    seed = int(seed)
    rid = f"H11COT_{arm}_s{seed}"
    wall0, cpu0 = time.perf_counter(), time.process_time()
    model = create_model(arm, cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    rng = np.random.default_rng(seed + 900000)
    upd, batch, clip, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["clip"]), float(cfg["gate"]), int(cfg["eval_interval"])
    hybrid_ce = int(cfg["hybrid_ce_updates"])
    rl_coef, ent_coef = float(cfg["rl_coef"]), float(cfg["entropy_coef"])
    baseline = float(cfg["baseline_init"])
    base_ema = float(cfg["baseline_ema"])
    train_tok, train_mid, train_tgt = data["train_tokens"], data["train_mid"], data["train_target"]
    val_tok, val_mid, val_tgt = data["val_tokens"], data["val_mid"], data["val_target"]
    hist = []
    vm = eval_model(model, val_tok, val_mid, val_tgt, arm)
    hist.append({
        "update": 0, "val_final_acc": vm["final_acc"], "val_final_ce": vm["final_ce"],
        "val_mid_acc": vm["mid_acc"], "val_mid_ce": vm["mid_ce"], "val_pass": bool(vm["final_acc"] >= gate),
    })
    for step in range(1, upd + 1):
        idx = rng.integers(0, len(train_tok), batch)
        xb = torch.tensor(train_tok[idx], dtype=torch.long)
        ym = torch.tensor(train_mid[idx], dtype=torch.long)
        yf = torch.tensor(train_tgt[idx], dtype=torch.long)
        opt.zero_grad()
        mode = arm
        if arm == "HYBRID_COT_RL":
            mode = "SUP_COT_TEACHER" if step <= hybrid_ce else "RL_COT_PROCESS"
        if mode == "SUP_FINAL":
            logits = model(xb)
            loss = F.cross_entropy(logits, yf, reduction="mean")
        elif mode == "SUP_COT_TEACHER":
            mid_logits = model.forward_last(xb)[:, :4]
            aug = torch.cat([xb, ym.unsqueeze(1)], dim=1)
            final_logits = model.forward_last(aug)[:, 4:8]
            loss = F.cross_entropy(mid_logits, ym, reduction="mean") + F.cross_entropy(final_logits, yf, reduction="mean")
        else:
            mid_logits = model.forward_last(xb)[:, :4]
            dist = torch.distributions.Categorical(logits=mid_logits)
            mid_sampled = dist.sample()
            logp = dist.log_prob(mid_sampled)
            entropy = dist.entropy().mean()
            aug = torch.cat([xb, mid_sampled.unsqueeze(1)], dim=1)
            final_logits = model.forward_last(aug)[:, 4:8]
            ce_final = F.cross_entropy(final_logits, yf, reduction="mean")
            with torch.no_grad():
                r_mid = (mid_sampled == ym).float()
                r_fin = (final_logits.argmax(dim=1) == yf).float()
                reward = 0.5 * (r_mid + r_fin)
                adv = reward - baseline
                baseline = base_ema * baseline + (1.0 - base_ema) * float(reward.mean().item())
            loss = ce_final + rl_coef * (-(logp * adv).mean()) - ent_coef * entropy
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if step % ev == 0:
            vm = eval_model(model, val_tok, val_mid, val_tgt, arm)
            hist.append({
                "update": step, "val_final_acc": vm["final_acc"], "val_final_ce": vm["final_ce"],
                "val_mid_acc": vm["mid_acc"], "val_mid_ce": vm["mid_ce"], "val_pass": bool(vm["final_acc"] >= gate),
            })
    fv = eval_model(model, val_tok, val_mid, val_tgt, arm)
    test = {}
    for k in cfg["test_ks"]:
        test[str(k)] = eval_model(model, data[f"test_tokens_{k}"], data[f"test_mid_{k}"], data[f"test_target_{k}"], arm)
    ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
    torch.save(model.state_dict(), ck)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    params = int(sum(p.numel() for p in model.parameters()))
    rec = {
        "run_id": rid, "version": VERSION, "model": "TwoHopCoTTransformer" if arm != "SUP_FINAL" else "StoryTransformerClassifier",
        "training_algorithm": arm, "seed": seed, "vocab": int(cfg["vocab"]), "status": "ok",
        "updates": upd, "params": params,
        "final_val_final_acc": fv["final_acc"], "final_val_final_ce": fv["final_ce"],
        "final_val_mid_acc": fv["mid_acc"], "final_val_mid_ce": fv["mid_ce"],
        "final_val_pass": bool(fv["final_acc"] >= gate),
        "mid_val_pass": (bool(fv["mid_acc"] >= gate) if fv["mid_acc"] is not None else None),
        "final_test": test, "history": hist,
        "cpu_seconds": cpu, "wall_seconds": wall,
        "checkpoint": f"checkpoints/{rid}.pt", "checkpoint_sha256": raw_hash(ck),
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
            parts = [f"[{len(results)}/{len(tasks)}] {rec['run_id']} val_final={rec['final_val_final_acc']:.3f}"]
            if rec["final_val_mid_acc"] is not None:
                parts.append(f"val_mid={rec['final_val_mid_acc']:.3f}")
            parts.append("test_final=" + ",".join(f"k{k}:{rec['final_test'][str(k)]['final_acc']:.3f}" for k in cfg["test_ks"]))
            if rec["final_val_mid_acc"] is not None:
                parts.append("test_mid=" + ",".join(f"k{k}:{rec['final_test'][str(k)]['mid_acc']:.3f}" for k in cfg["test_ks"]))
            parts.append(f"cpu={rec['cpu_seconds']:.2f}s")
            print(" ".join(parts), flush=True)
    records = [results[f"H11COT_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "training_algorithm", "seed", "final_val_final_acc", "final_val_final_ce", "final_val_mid_acc", "final_val_mid_ce", "final_val_pass"] + [f"final_acc_k{k}" for k in cfg["test_ks"]] + ["params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r.get(k, "") for k in fields if k in r}
            for k in cfg["test_ks"]:
                row[f"final_acc_k{k}"] = r["final_test"][str(k)]["final_acc"]
            wr.writerow(row)
    summary = {}
    model_verdicts = {}
    verdicts = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["training_algorithm"] == arm]
        is_cot = arm != "SUP_FINAL"
        fv_pass_count = int(sum(r["final_val_pass"] for r in rs))
        mv_pass_count = int(sum(bool(r["mid_val_pass"]) for r in rs)) if is_cot else None
        med_final_acc = {str(k): float(statistics.median([r["final_test"][str(k)]["final_acc"] for r in rs])) for k in cfg["test_ks"]}
        med_mid_acc = {str(k): float(statistics.median([r["final_test"][str(k)]["mid_acc"] for r in rs])) for k in cfg["test_ks"]} if is_cot else None
        summary[arm] = {
            "n": len(rs), "final_val_pass_count": fv_pass_count, "mid_val_pass_count": mv_pass_count,
            "median_final_val_acc": float(statistics.median([r["final_val_final_acc"] for r in rs])),
            "median_final_val_ce": float(statistics.median([r["final_val_final_ce"] for r in rs])),
            "median_mid_val_acc": (float(statistics.median([r["final_val_mid_acc"] for r in rs])) if is_cot else None),
            "median_mid_val_ce": (float(statistics.median([r["final_val_mid_ce"] for r in rs])) if is_cot else None),
            "median_test_final_accuracy": med_final_acc,
            "median_test_mid_accuracy": med_mid_acc,
            "median_test_final_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["final_ce"] for r in rs])) for k in cfg["test_ks"]},
            "median_test_mid_ce": ({str(k): float(statistics.median([r["final_test"][str(k)]["mid_ce"] for r in rs])) for k in cfg["test_ks"]} if is_cot else None),
            "params": int(rs[0]["params"]), "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
        learned = bool(fv_pass_count == 3 and (mv_pass_count == 3 if is_cot else True))
        final_ok = all(med_final_acc[k] >= float(v) for k, v in cfg["thresholds"].items())
        mid_ok = all(med_mid_acc[k] >= float(v) for k, v in cfg["thresholds"].items()) if is_cot else True
        state = "SUPPORTED" if (learned and final_ok and mid_ok) else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
        model_verdicts[arm] = state
        verdicts[arm] = f"H11_COT_{arm}_{state}"
    rl_supported = any(model_verdicts[a] == "SUPPORTED" for a in RL_ARMS)
    verdicts["overall"] = "H11_RELQA_COT_RL_SUPPORTED" if rl_supported else "H11_RELQA_COT_RL_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_relqa_cot_rl_hybrid",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 12, "prior_learning_attempts": 2279,
        "cumulative_learning_attempts": 2291, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "model_verdicts": model_verdicts, "verdicts": verdicts,
        "limits": "Synthetic10-token two-hop relational QA toy,4 entities/3 relations,k4 facts train/val/test k4/6/8, one minimal2-layer Transformer d16/out8 wrapper,4 armsx3 fresh seeds,6000 updates,batch64,lr0.003,CPU single-thread per run (parallel workers; per-run CPU timing); two-pass CoT inference and single-sample mid-token REINFORCE with process+final reward; verifier replays full training trajectories from seeds/minibatch RNG/policy RNG; no KV-cache efficiency measurement, natural language/open-domain semantics/reasoning scalability/scaled LLM/wall-clock efficiency or broad H11/R14/R15/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "model_verdicts": model_verdicts, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
