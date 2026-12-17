"""H11/R14/R15 two-hop relational QA one-hop-to-two-hop curriculum runner v2 (12 fresh runs)."""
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
from src.h11_story_model import StoryRNN, StoryTransformerClassifier  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h11_twohop_relqa_curriculum_v2"
CONFIG_PATH = ROOT / "configs" / "h11_twohop_relqa_curriculum_v2.json"
MANIFEST_PATH = EXP_OUT / "h11rc_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_twohop_relqa_curriculum_v2"))
VERSION = "h11_twohop_relqa_curriculum_v2"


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
    one_tok = data["onehop_train_tokens"]
    one_tgt = data["onehop_train_target"]
    train_tok = data["train_tokens"]
    train_tgt = data["train_target"]
    val_tok = data["val_tokens"]
    val_tgt = data["val_target"]
    vocab = int(cfg["vocab"])
    upd1, upd2, batch, lr_base, gate, ev = int(cfg["updates_stage1"]), int(cfg["updates_stage2"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    upd = upd1 + upd2
    clip = float(cfg["clip"])
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["models"]) * len(cfg["model_seeds"])
    for spec in cfg["models"]:
        for seed0 in cfg["model_seeds"]:
            seed = int(seed0)
            name = spec["name"]
            rid = f"H11RC_{name}_s{seed}"
            wall0, cpu0 = time.perf_counter(), time.process_time()
            torch.manual_seed(seed)
            if spec["arch"] == "ARC":
                model = StoryRNN(int(spec["width"]), vocab, 4)
                lr = lr_base
            else:
                model = StoryTransformerClassifier(vocab, 4, int(spec["d_model"]), int(spec["nhead"]), int(spec["ff"]), int(spec["nlayers"]), int(spec["max_rel"]))
                lr = float(spec["lr"])
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            rng = np.random.default_rng(seed + 900000)
            for step in range(1, upd1 + 1):
                idx = rng.integers(0, len(one_tok), batch)
                xb = torch.tensor(one_tok[idx], dtype=torch.long)
                yb = torch.tensor(one_tgt[idx], dtype=torch.long)
                opt.zero_grad()
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, reduction="mean")
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite stage1 loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
            s1_acc, s1_ce = metrics_from_tokens(model, one_tok, one_tgt)
            hist = []
            va, vc = metrics_from_tokens(model, val_tok, val_tgt)
            hist.append({"update": upd1, "val_acc": va, "val_ce": vc, "val_pass": bool(va >= gate)})
            for step2 in range(1, upd2 + 1):
                idx = rng.integers(0, len(train_tok), batch)
                xb = torch.tensor(train_tok[idx], dtype=torch.long)
                yb = torch.tensor(train_tgt[idx], dtype=torch.long)
                opt.zero_grad()
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, reduction="mean")
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite stage2 loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step()
                if step2 % ev == 0:
                    va, vc = metrics_from_tokens(model, val_tok, val_tgt)
                    hist.append({"update": upd1 + step2, "val_acc": va, "val_ce": vc, "val_pass": bool(va >= gate)})
            va, vc = metrics_from_tokens(model, val_tok, val_tgt)
            test = {}
            for k in cfg["test_ks"]:
                acc, ce = metrics_from_tokens(model, data[f"test_tokens_{k}"], data[f"test_target_{k}"])
                test[str(k)] = {"acc": acc, "ce": ce}
            ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
            torch.save(model.state_dict(), ck)
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            params = int(sum(p.numel() for p in model.parameters()))
            if spec["arch"] == "TF":
                cache_bytes = {}
                for k in cfg["test_ks"]:
                    one = torch.tensor(data[f"test_tokens_{k}"][:1], dtype=torch.long)
                    with torch.no_grad():
                        _, bytes_total = model.forward_cached_logits_and_bytes(one)
                    cache_bytes[str(4 * int(k) + 5)] = int(bytes_total)
                mem = {"state_bytes": None, "kv_cache_bytes_by_length": cache_bytes}
            else:
                mem = {"state_bytes": int(spec["width"] * 4), "kv_cache_bytes_by_length": None}
            rec = {
                "run_id": rid, "version": VERSION, "model": name, "arch": spec["arch"], "spec": spec,
                "seed": seed, "vocab": vocab, "status": "ok", "updates": upd, "updates_stage1": upd1, "updates_stage2": upd2, "stage1_train_acc": s1_acc, "stage1_train_ce": s1_ce, "params": params,
                "final_val_acc": va, "final_val_ce": vc, "final_val_pass": bool(va >= gate),
                "final_test": test, "memory": mem, "history": hist, "cpu_seconds": cpu,
                "wall_seconds": wall, "checkpoint": f"checkpoints/{rid}.pt",
                "checkpoint_sha256": raw_hash(ck), "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_acc={va:.3f} val_ce={vc:.3f} test_acc=" + ",".join(f"k{k}:{test[str(k)]['acc']:.3f}" for k in cfg["test_ks"]) + f" cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "model", "arch", "seed", "final_val_acc", "final_val_ce", "final_val_pass"] + [f"acc_k{k}" for k in cfg["test_ks"]] + ["params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r[k] for k in ["run_id", "model", "arch", "seed", "final_val_acc", "final_val_ce", "final_val_pass", "params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]}
            for k in cfg["test_ks"]:
                row[f"acc_k{k}"] = r["final_test"][str(k)]["acc"]
            wr.writerow(row)
    summary = {}
    for spec in cfg["models"]:
        name = spec["name"]
        rs = [r for r in records if r["model"] == name]
        summary[name] = {
            "n": len(rs),
            "val_pass_count": int(sum(r["final_val_acc"] >= gate for r in rs)),
            "median_final_val_acc": float(statistics.median([r["final_val_acc"] for r in rs])),
            "median_final_val_ce": float(statistics.median([r["final_val_ce"] for r in rs])),
            "median_test_accuracy": {str(k): float(statistics.median([r["final_test"][str(k)]["acc"] for r in rs])) for k in cfg["test_ks"]},
            "median_test_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["ce"] for r in rs])) for k in cfg["test_ks"]},
            "params": int(rs[0]["params"]),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
            "memory_example": rs[0]["memory"],
        }
    cand = [m["name"] for m in cfg["models"] if m["arch"] == "TF"]
    order = {n: i for i, n in enumerate(cand)}
    selected = sorted(cand, key=lambda n: (-summary[n]["val_pass_count"], summary[n]["median_final_val_ce"], order[n]))[0]
    model_verdicts = {}
    for name in summary:
        s = summary[name]
        learned = bool(s["val_pass_count"] == 3)
        meets = bool(learned and all(s["median_test_accuracy"][k] >= float(v) for k, v in cfg["thresholds"].items()))
        model_verdicts[name] = "SUPPORTED" if meets else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
    arc_supported = any(model_verdicts[n] == "SUPPORTED" for n in ("ARC_W28", "ARC_W56"))
    tf_supported = model_verdicts[selected] == "SUPPORTED"
    overall = "H11_RELQA_CURRICULUM_KV_COMPARISON_SUPPORTED" if (arc_supported and tf_supported) else "H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED"
    comparison = {
        "selected_tf_by_validation": selected,
        "arc_any_width_supported": bool(arc_supported),
        "transformer_selected_supported": bool(tf_supported),
        "arc_state_bytes_by_model": {n: summary[n]["memory_example"]["state_bytes"] for n in ("ARC_W28", "ARC_W56")},
        "transformer_kv_cache_bytes_by_length": summary[selected]["memory_example"]["kv_cache_bytes_by_length"],
    }
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_twohop_relational_qa_curriculum_comparison",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 12, "prior_learning_attempts": 2216,
        "cumulative_learning_attempts": 2228, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "model_verdicts": model_verdicts, "overall_verdict": overall,
        "memory_comparison": comparison,
        "limits": "Synthetic10-token two-hop relational composition QA toy,4 entities/3 relations, trainL21/testL21/29/37, ARC widths28/56 vs one minimal2-layer relative-bias Transformer d16 with2 LR candidates selected on validation,3 fresh seeds,8000 updates, CPU only; implementation-specific bytes; no wall-clock efficiency/natural-language/open-domain semantics/reasoning/scaled Transformer or broad H11/R14/R15/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "model_verdicts": model_verdicts, "overall_verdict": overall, "memory_comparison": comparison}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
