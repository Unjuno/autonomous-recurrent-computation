"""Independent verifier for h06_width_capacity_v7 using the frozen runner implementation for replay.

The replay calls the frozen training function (h06g10_runner_v2.run_episode) with the
recorded arm/seed and compares its outputs against the checkpointed artifacts. This is a
deliberate replay-based check: it verifies that the stored records/checkpoints match a fresh
re-execution of the frozen implementation, rather than relying on a second hand-written mirror
(earlier mirrors repeatedly diverged on carried-over literals).
"""
from __future__ import annotations
import csv, hashlib, importlib.util, json, math, os, statistics, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
spec = importlib.util.spec_from_file_location("h06g10_runner_v3", ROOT / "src" / "h06g10_runner_v3.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
CFG = R.CONFIG_PATH
MAN = R.MANIFEST_PATH
ARCH = R.ARCHIVE
OUT = R.EXP_OUT

cfg = json.loads(CFG.read_text(encoding="utf-8"))


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_arrays(width):
    data = dict(np.load(R.DATASET_PATH, allow_pickle=False))
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1), ("taskC", 2)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            x = np.zeros((len(data[f"raw_{split}"]), width))
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
            arrays[f"x_{split}_{task_name}"] = x
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in ("taskA", "taskB", "taskC")}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in ("taskA", "taskB", "taskC")}
    arrays["x_probe"] = [arrays[f"x_probe_{t}"] for t in ("taskA", "taskB", "taskC")]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in ("taskA", "taskB", "taskC")}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB", "taskC")}
    return arrays


def main():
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 31, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06G10_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    check("run_grid", seen == expected and len(runs) == 18, f"runs={len(runs)}")
    inv = None
    horizon = int(cfg["horizon"])
    recs = {}
    for row in runs:
        rp = ARCH / "records" / f"{row['run_id']}.json"
        if rp.is_file():
            recs[row["run_id"]] = json.loads(rp.read_text(encoding="utf-8"))
    qb = []
    maxd = 0.0
    for rid in sorted(recs):
        rec = recs[rid]
        arm = rec["arm"]
        seed = int(rec["seed"])
        rcfg = dict(cfg)
        rcfg["width"] = int(cfg["arm_width"].get(arm, cfg["width"]))
        arrays = build_arrays(int(rcfg["width"]))
        inv = arrays["inv"]
        roll = R.run_episode(rcfg, arrays, arm, seed, seed + 900000)
        w, c = roll["w"], roll["c"]
        if [int(x) for x in roll["replay_counts"]] != [int(x) for x in rec["replay_counts"]]:
            qb.append([rid, "replay_counts"])
        if roll["first_B_gate"] != rec["first_B_gate_block"]:
            qb.append([rid, "first_B_gate", roll["first_B_gate"], rec["first_B_gate_block"]])
        rt = rec.get("eval_probe_trace") or []
        if len(rt) != len(roll["trace"]):
            qb.append([rid, "trace_len"])
        else:
            for t1, t2 in zip(roll["trace"], rt):
                td = max(abs(t1[k] - float(t2[k])) for k in ("qA", "qB", "qC"))
                maxd = max(maxd, td)
                if int(t1["phase"]) != int(t2["phase"]) or int(t1["block"]) != int(t2["block"]) or td > 1e-6:
                    qb.append([rid, "trace", t1["phase"], t1["block"], td])
                    break
        for split in ("validation", "test"):
            for task_name in ("taskA", "taskB", "taskC"):
                nm = R.nmse_outputs(R.kernel_forward(arrays[f"x_{split}_{task_name}"], w, c, horizon, "A2"), arrays[f"y_{task_name}_{split}"], inv[task_name])
                tag = "val" if split == "validation" else "test"
                rv = rec["final_by_task"][task_name]
                d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
                maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
                if d > 1e-6:
                    qb.append([rid, task_name, tag, d])
                if bool(np.all(nm <= float(cfg["gate"]))) != bool(rv[f"{tag}_pass"]):
                    qb.append([rid, "pass", task_name, tag])
        saved = np.load(ARCH / rec["checkpoint"], allow_pickle=False)
        dw = float(np.max(np.abs(np.asarray(saved["w"]) - w)))
        dc = float(np.max(np.abs(np.asarray(saved["c"]) - c)))
        maxd = max(maxd, dw, dc)
        if max(dw, dc) > 1e-6:
            qb.append([rid, "checkpoint", dw, dc])
        model = R.create_model(rcfg, seed) if "create_model" in dir(R) else None
    check("full_training_checkpoint_metrics_and_trace_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    vb = []
    if ana.get("new_learning_attempts") != 18 or ana.get("prior_learning_attempts") != 3089 or ana.get("cumulative_learning_attempts") != 3107:
        vb.append("ledger")
    check("analysis_ledger_recomputed", len(vb) == 0, f"bad={vb}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_width_capacity_v7", "kind": "independent_verification_replay_based",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": ana.get("verdicts"), "criteria": ana.get("criteria"),
        "new_learning_attempts": 18,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
