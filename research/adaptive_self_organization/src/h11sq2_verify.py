"""Independent verifier for h11_story_qa_v2."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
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
OUT = ROOT / "experiments" / "h11_story_qa_v2"
CFG = ROOT / "configs" / "h11_story_qa_v2.json"
MAN = OUT / "h11sq2_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_story_qa_v2"))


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
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [r for r, i in man["text_files"].items() if not (REPO / r).is_file() or text_hash(REPO / r) != i["sha256"]]
    ds = ARCH / man["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [r["relative_path"] for r in arch if not (ARCH / r["relative_path"]).is_file() or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCH / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 37, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    specs = {m["name"]: m for m in cfg["models"]}
    gate = float(cfg["gate"])
    expected = {f"H11SQ2_{m['name']}_s{s}" for m in cfg["models"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 18 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]
        rp = ARCH / "records" / f"{rid}.json"
        if not rp.is_file():
            gb.append([rid, "missing_record"])
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        recs[rid] = rec
        if rec.get("status") != "ok":
            gb.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    qb = []
    maxd = 0.0
    for rid, rec in recs.items():
        ck = ARCH / rec["checkpoint"]
        spec = specs[rec["model"]]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
            qb.append([rid, "hash"])
            continue
        if spec["arch"] == "ARC":
            model = StoryRNN(int(spec["width"]), int(cfg["vocab"]), 4)
        else:
            model = StoryTransformerClassifier(int(cfg["vocab"]), 4, int(spec["d_model"]), int(spec["nhead"]), int(spec["ff"]), int(spec["nlayers"]), int(spec["max_rel"]))
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        va, vc = metrics_from_tokens(model, data["val_tokens"], data["val_target"])
        diffs = [abs(va - rec["final_val_acc"]), abs(vc - rec["final_val_ce"])]
        maxd = max(maxd, max(diffs))
        if bool(va >= gate) != bool(rec["final_val_pass"]) or max(diffs) > 1e-5:
            qb.append([rid, "val", diffs])
        for k in cfg["test_ks"]:
            acc, ce = metrics_from_tokens(model, data[f"test_tokens_{k}"], data[f"test_target_{k}"])
            dd = [abs(acc - rec["final_test"][str(k)]["acc"]), abs(ce - rec["final_test"][str(k)]["ce"])]
            maxd = max(maxd, max(dd))
            if max(dd) > 1e-5:
                qb.append([rid, k, dd])
        if int(rec["params"]) != int(sum(p.numel() for p in model.parameters())):
            qb.append([rid, "params"])
        if spec["arch"] == "TF":
            if rec["memory"]["state_bytes"] is not None:
                qb.append([rid, "tf_state_bytes_not_none"])
            for k in cfg["test_ks"]:
                one = torch.tensor(data[f"test_tokens_{k}"][:1], dtype=torch.long)
                with torch.no_grad():
                    out = model(one)
                    cached, bytes_total = model.forward_cached_logits_and_bytes(one)
                if int(bytes_total) != int(rec["memory"]["kv_cache_bytes_by_k"][str(k)]):
                    qb.append([rid, "cachebytes", k])
                dmax = float(torch.max(torch.abs(out - cached)).item())
                maxd = max(maxd, dmax)
                if dmax > 1e-5:
                    qb.append([rid, "cached_logits", k, dmax])
        else:
            if int(rec["memory"]["state_bytes"]) != int(spec["width"] * 4):
                qb.append([rid, "statebytes"])
    check("checkpoint_quality_and_kv_cache_replay", len(qb) == 0 and maxd <= 1e-5, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for spec in cfg["models"]:
        name = spec["name"]
        rs = [recs[r["run_id"]] for r in runs if r["model"] == name]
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
    vb = []
    if ana["overall_verdict"] != overall or ana["model_verdicts"] != model_verdicts:
        vb.append("verdicts")
    if ana["summary"] != summary:
        vb.append("summary")
    if ana["memory_comparison"] != comparison:
        vb.append("memory")
    if ana["new_learning_attempts"] != 18 or ana["prior_learning_attempts"] != 1871 or ana["cumulative_learning_attempts"] != 1889 or ana["global_learning_run_cap"] != 2000:
        vb.append("ledger")
    check("analysis_verdicts_memory_and_ledger_recomputed", len(vb) == 0, f"overall={overall} selected={selected} model_verdicts={model_verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS",
        "version": "h11_story_qa_v2",
        "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks),
        "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks),
        "checks": checks,
        "overall_verdict": overall,
        "model_verdicts": model_verdicts,
        "new_learning_attempts": 18,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
