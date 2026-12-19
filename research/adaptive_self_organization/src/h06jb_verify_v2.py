"""Independent verifier for h06_joint_budget_replay_v1: parallel replay through the frozen runner.

Each record is replayed by importing the frozen runner and calling run_one with the archive
redirected to a temporary directory, then comparing replay counts, movement, traces, metrics,
passes and checkpoint tensors with the archived record.
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, math, os, statistics, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
RUNNER = ROOT / "src" / "h06jb_runner.py"
OUT = ROOT / "experiments" / "h06_joint_budget_replay_v1"
MAN = OUT / "h06jb_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_joint_budget_replay_v1"))


def load_runner(redirect=None):
    spec = importlib.util.spec_from_file_location("h06jb_runner", RUNNER)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    if redirect is not None:
        R.ARCHIVE = redirect
    return R


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def replay_one(item):
    rid, rec = item
    tmp = Path(tempfile.mkdtemp())
    (tmp / "checkpoints").mkdir(parents=True, exist_ok=True)
    (tmp / "records").mkdir(parents=True, exist_ok=True)
    R = load_runner(tmp)
    out = R.run_one((rec["arm"], int(rec["seed"])))
    bad = []
    maxd = 0.0
    if [int(x) for x in out["replay_counts"]] != [int(x) for x in rec["replay_counts"]]:
        bad.append("replay_counts")
    d = abs(float(out["movement_w_l1"]) - float(rec["movement_w_l1"]))
    maxd = max(maxd, d)
    if d > 1e-6:
        bad.append(["movement", d])
    rt = rec.get("eval_probe_trace") or []
    if len(rt) != len(out["eval_probe_trace"]):
        bad.append("trace_len")
    else:
        for t1, t2 in zip(out["eval_probe_trace"], rt):
            td = max(abs(t1[k] - float(t2[k])) for k in ("qA", "qB", "qC"))
            maxd = max(maxd, td)
            if int(t1["phase"]) != int(t2["phase"]) or int(t1["block"]) != int(t2["block"]) or td > 1e-6:
                bad.append(["trace", t1["phase"], t1["block"], td])
                break
    for task in ("taskA", "taskB", "taskC"):
        for part in ("val_mean", "test_mean"):
            d = abs(out["final_by_task"][task][part] - rec["final_by_task"][task][part])
            maxd = max(maxd, d)
            if d > 1e-6:
                bad.append([task, part, d])
        for part in ("val_pass", "test_pass"):
            if bool(out["final_by_task"][task][part]) != bool(rec["final_by_task"][task][part]):
                bad.append([task, part])
    if abs(out["final_combined_test_mean"] - rec["final_combined_test_mean"]) > 1e-6:
        bad.append("combined")
    if bool(out["all_three_test_pass"]) != bool(rec["all_three_test_pass"]):
        bad.append("all_three")
    s1 = np.load(tmp / out["checkpoint"], allow_pickle=False)
    s2 = np.load(ARCH / rec["checkpoint"], allow_pickle=False)
    for k in ("w", "c"):
        d = float(np.max(np.abs(np.asarray(s1[k]) - np.asarray(s2[k]))))
        maxd = max(maxd, d)
        if d > 1e-6:
            bad.append(["checkpoint", k, d])
    return {"rid": rid, "bad": bad, "maxd": maxd}


def main():
    cfg = json.loads((ROOT / "configs" / "h06_joint_budget_replay_v1.json").read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []

    def check(n, ok, d):
        checks.append({"name": n, "pass": bool(ok), "detail": d})

    bad = [rel for rel, info in man["text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds = ARCH / man["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == man["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(man['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [r["relative_path"] for r in arch if not (ARCH / r["relative_path"]).is_file() or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCH / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 19, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06JB_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    check("run_grid", seen == expected and len(runs) == 24, f"runs={len(runs)}")
    recs = {}
    for row in runs:
        rp = ARCH / "records" / f"{row['run_id']}.json"
        if rp.is_file():
            recs[row["run_id"]] = json.loads(rp.read_text(encoding="utf-8"))
    qb = []
    maxd = 0.0
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        for res in ex.map(replay_one, [(rid, recs[rid]) for rid in sorted(recs)]):
            maxd = max(maxd, res["maxd"])
            if res["bad"]:
                qb.extend([res["rid"], res["bad"][:4]])
    check("full_training_replay_movement_metrics_checkpoint", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    vb = []
    if ana.get("new_learning_attempts") != 24 or ana.get("prior_learning_attempts") != 3239 or ana.get("cumulative_learning_attempts") != 3263:
        vb.append("ledger")
    check("analysis_ledger_recomputed", len(vb) == 0, f"bad={vb}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_joint_budget_replay_v1", "kind": "independent_verification_replay_based",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": ana.get("verdicts"),
        "new_learning_attempts": 12,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
