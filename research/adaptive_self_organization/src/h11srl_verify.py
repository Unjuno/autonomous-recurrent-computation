"""Independent verifier for h11_story_rl_v1."""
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
from src.h11_story_rl_model import StoryTransformerRL  # noqa: E402
OUT = ROOT / "experiments" / "h11_story_rl_v1"
CFG = ROOT / "configs" / "h11_story_rl_v1.json"
MAN = OUT / "h11srl_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_story_rl_v1"))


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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 31, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    expected = {f"H11SRL_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 15 else [["grid", len(runs)]]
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
    gate = float(cfg["gate"])
    for rid, rec in recs.items():
        ck = ARCH / rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
            qb.append([rid, "hash"])
            continue
        model = StoryTransformerRL(int(cfg["vocab"]), 4, int(cfg["d_model"]), int(cfg["nhead"]), int(cfg["ff"]), int(cfg["nlayers"]), int(cfg["max_rel"]))
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        va, vc = metrics_from_tokens(model, data["val_tokens"], data["val_target"])
        diffs = [abs(va - rec["final_val_acc"]), abs(vc - rec["final_val_ce"])]
        maxd = max(maxd, max(diffs))
        if max(diffs) > 1e-5 or bool(va >= gate) != bool(rec["final_val_pass"]):
            qb.append([rid, "val", diffs])
        for k in cfg["test_ks"]:
            acc, ce = metrics_from_tokens(model, data[f"test_tokens_{k}"], data[f"test_target_{k}"])
            dd = [abs(acc - rec["final_test"][str(k)]["acc"]), abs(ce - rec["final_test"][str(k)]["ce"])]
            maxd = max(maxd, max(dd))
            if max(dd) > 1e-5:
                qb.append([rid, k, dd])
        if int(rec["params"]) != int(sum(p.numel() for p in model.parameters())):
            qb.append([rid, "params"])
    check("checkpoint_quality_replay", len(qb) == 0 and maxd <= 1e-5, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["training_algorithm"] == arm]
        summary[arm] = {
            "n": len(rs), "val_pass_count": int(sum(r["final_val_acc"] >= gate for r in rs)),
            "median_final_val_acc": float(statistics.median([r["final_val_acc"] for r in rs])),
            "median_final_val_ce": float(statistics.median([r["final_val_ce"] for r in rs])),
            "median_test_accuracy": {str(k): float(statistics.median([r["final_test"][str(k)]["acc"] for r in rs])) for k in cfg["test_ks"]},
            "median_test_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["ce"] for r in rs])) for k in cfg["test_ks"]},
            "params": int(rs[0]["params"]), "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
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
    vb = []
    if ana["summary"] != summary or ana["model_verdicts"] != model_verdicts or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 15 or ana["prior_learning_attempts"] != 2015 or ana["cumulative_learning_attempts"] != 2030:
        vb.append("ledger")
    check("analysis_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h11_story_rl_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
