"""H11/R14/R15 story-QA cross-entropy objective v2 runner (18 fresh runs)."""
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
EXP_OUT = ROOT / "experiments" / "h11_story_qa_v2"
CONFIG_PATH = ROOT / "configs" / "h11_story_qa_v2.json"
MANIFEST_PATH = EXP_OUT / "h11sq2_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_story_qa_v2"))
VERSION = "h11_story_qa_v2"


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def metrics_from_tokens(model, tokens_np, target_np):
    with torch.no_grad():
        logits_t = model(torch.tensor(tokens_np, dtype=torch.long))
        logits = logits_t.numpy().astype(np.float64)
        tgt_t = torch.tensor(target_np, dtype=torch.long)
        ce = float(F.cross_entropy(logits_t, tgt_t, reduction="mean").item())
    acc = float(np.mean(logits.argmax(axis=1) == target_np))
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
    upd, batch, lr_base, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    clip = float(cfg["clip"])
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["models"]) * len(cfg["model_seeds"])
    for spec in cfg["models"]:
        for seed in cfg["model_seeds"]:
            seed = int(seed)
            name = spec["name"]
            rid = f"H11SQ2_{name}_s{seed}"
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
            hist = []

            def loss_for_idx(idx):
                xb = torch.tensor(train_tok[idx], dtype=torch.long)
                logits = model(xb)
                tgt = torch.tensor(train_tgt[idx], dtype=torch.long)
                return F.cross_entropy(logits, tgt, reduction="mean")

            va, vc = metrics_from_tokens(model, val_tok, val_tgt)
            hist.append({"update": 0, "val_acc": va, "val_ce": vc, "val_pass": bool(va >= gate)})
            for step in range(1, upd + 1):
                idx = rng.integers(0, len(train_tok), batch)
                opt.zero_grad()
                loss = loss_for_idx(idx)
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
            if spec["arch"] == "TF":
                cache_bytes = {}
                max_diff = 0.0
                for k in cfg["test_ks"]:
                    one = torch.tensor(data[f"test_tokens_{k}"][:1], dtype=torch.long)
                    with torch.no_grad():
                        out = model(one)
                        cached, bytes_total = model.forward_cached_logits_and_bytes(one)
                    dmax = float(torch.max(torch.abs(out - cached)).item())
                    max_diff = max(max_diff, dmax)
                    cache_bytes[str(k)] = int(bytes_total)
                lenmap = {str(4 * int(k) + 4): cache_bytes[str(k)] for k in cfg["test_ks"]}
                mem = {
                    "kv_cache_bytes_by_k": cache_bytes,
                    "kv_cache_bytes_by_length": lenmap,
                    "kv_cache_max_over_min": float(cache_bytes[str(max(cfg["test_ks"]))] / cache_bytes[str(min(cfg["test_ks"]))]),
                    "cached_vs_full_max_abs_diff": max_diff,
                    "state_bytes": None,
                }
            else:
                mem = {
                    "kv_cache_bytes_by_k": None,
                    "kv_cache_bytes_by_length": None,
                    "kv_cache_max_over_min": None,
                    "cached_vs_full_max_abs_diff": None,
                    "state_bytes": int(spec["width"] * 4),
                }
            rec = {
                "run_id": rid,
                "version": VERSION,
                "model": name,
                "arch": spec["arch"],
                "spec": spec,
                "seed": seed,
                "vocab": vocab,
                "loss": "cross_entropy",
                "status": "ok",
                "updates": upd,
                "params": params,
                "final_val_acc": va,
                "final_val_ce": vc,
                "final_val_pass": bool(va >= gate),
                "final_test": test,
                "memory": mem,
                "history": hist,
                "cpu_seconds": cpu,
                "wall_seconds": wall,
                "checkpoint": f"checkpoints/{rid}.pt",
                "checkpoint_sha256": raw_hash(ck),
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_acc={va:.3f} val_ce={vc:.3f} test_acc=" + ",".join(f"k{k}:{test[str(k)]['acc']:.3f}" for k in cfg["test_ks"]) + f" cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "model", "arch", "seed", "final_val_acc", "final_val_ce", "final_val_pass"] + [f"acc_k{k}" for k in cfg["test_ks"]] + [f"ce_k{k}" for k in cfg["test_ks"]] + ["params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            row = {k: r[k] for k in ["run_id", "model", "arch", "seed", "final_val_acc", "final_val_ce", "final_val_pass", "params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]}
            for k in cfg["test_ks"]:
                row[f"acc_k{k}"] = r["final_test"][str(k)]["acc"]
                row[f"ce_k{k}"] = r["final_test"][str(k)]["ce"]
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
    arc_supported = any(model_verdicts[n] == "SUPPORTED" for n in ("ARC_W14", "ARC_W28", "ARC_W56"))
    tf_supported = model_verdicts[selected] == "SUPPORTED"
    overall = "H11_STORY_QA_CE_KV_COMPARISON_SUPPORTED" if (arc_supported and tf_supported) else "H11_STORY_QA_CE_KV_COMPARISON_NOT_SUPPORTED"
    comparison = {
        "selected_tf_by_validation": selected,
        "arc_any_width_supported": bool(arc_supported),
        "transformer_selected_supported": bool(tf_supported),
        "arc_state_bytes_by_width": {"ARC_W14": 56, "ARC_W28": 112, "ARC_W56": 224},
        "arc_state_bytes_by_model": {n: summary[n]["memory_example"]["state_bytes"] for n in ("ARC_W14", "ARC_W28", "ARC_W56")},
        "transformer_kv_cache_bytes_by_k": summary[selected]["memory_example"]["kv_cache_bytes_by_k"],
        "transformer_kv_cache_bytes_by_length": summary[selected]["memory_example"]["kv_cache_bytes_by_length"],
        "transformer_kv_cache_max_over_min": summary[selected]["memory_example"]["kv_cache_max_over_min"],
    }
    analysis = {
        "study": "ARC-AOS",
        "version": VERSION,
        "kind": "new_preregistered_story_qa_cross_entropy_intervention",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg,
        "new_learning_attempts": 18,
        "prior_learning_attempts": 1871,
        "cumulative_learning_attempts": 1889,
        "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary,
        "model_verdicts": model_verdicts,
        "overall_verdict": overall,
        "memory_comparison": comparison,
        "limits": "Synthetic13-token latest-location story-QA task with4 persons/places, train L20/test L20/28/36, ARC widths14/28/56 vs one minimal2-layer relative-bias Transformer with3 LR candidates selected on validation and real KV cache, cross-entropy objective, 3 fresh seeds, CPU only; implementation-specific bytes, no wall-clock efficiency/natural-language/open-domain semantics/reasoning/scaled Transformer or broad H11/R14/R15/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall_verdict": overall, "model_verdicts": model_verdicts, "selected": selected, "memory_comparison": comparison}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
