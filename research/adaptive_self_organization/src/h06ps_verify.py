"""Independent verifier for h06_partial_sharing_v2."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
OUT = ROOT / "experiments" / "h06_partial_sharing_v2"
CFG = ROOT / "configs" / "h06_partial_sharing_v2.json"
MAN = OUT / "h06ps_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_partial_sharing_v2"))
TASKS = ("taskA", "taskB")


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


def nmse(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    man = json.loads(MAN.read_text(encoding="utf-8"))
    ana = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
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
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    y = {t: {s: data[f"{t}_{s}"] for s in ("train", "validation", "test")} for t in TASKS}
    inv = {t: 1.0 / y[t]["train"].var(axis=0, ddof=0) for t in TASKS}
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    gate = float(cfg["gate"])
    x_task = {t: {s: embed(raw[s], width, i) for s in ("train", "validation", "test")} for i, t in enumerate(TASKS)}
    rows = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    expected = {f"H06PS_{g}_s{s}" for g in cfg["groups"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in rows}
    recs = {}
    gb = [] if seen == expected and len(rows) == 18 else [["grid", len(rows)]]
    for row in rows:
        rid = row["run_id"]
        rp = ARCH / "records" / f"{rid}.json"
        if not rp.is_file():
            gb.append([rid, "missing"])
            continue
        rec = json.loads(rp.read_text(encoding="utf-8"))
        recs[rid] = rec
        if rec.get("status") != "ok":
            gb.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(rows)} bad={gb[:5]}")
    qb = []
    maxd = 0.0
    for rid, rec in recs.items():
        ck = ARCH / rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
            qb.append([rid, "hash"])
            continue
        d = dict(np.load(ck, allow_pickle=False))
        group = rec["group"]
        if group.startswith("PARTIAL_"):
            rank = int(rec["rank"])
            if d["U_taskA"].shape != (width, rank) or d["V_taskA"].shape != (rank, width):
                qb.append([rid, "shape"])
            params_count = int(d["w0"].size + d["c"].size + d["U_taskA"].size + d["V_taskA"].size + d["U_taskB"].size + d["V_taskB"].size)
            physical_wiring = float(sum(np.sum(np.abs(d[k])) for k in ("w0", "U_taskA", "V_taskA", "U_taskB", "V_taskB")))
        elif group == "FULL_SHARED":
            params_count = int(d["w0"].size + d["c"].size)
            physical_wiring = float(np.sum(np.abs(d["w0"])))
        else:
            params_count = int(d["w"].size + d["c"].size)
            physical_wiring = float(np.sum(np.abs(d["w"])))
        if int(rec["params"]) != params_count or abs(float(rec["physical_wiring_l1_sum"]) - physical_wiring) > 1e-10:
            qb.append([rid, "params_wiring"])
        if group in ("DEDICATED_A", "DEDICATED_B"):
            task = "taskA" if group == "DEDICATED_A" else "taskB"
            for split, key, flag in [("validation", "final_val_nmse", "final_val_pass"), ("test", "final_test_nmse", "final_test_pass")]:
                pred = kernel_forward(x_task[task][split], d["w"], d["c"], horizon, "A2")
                nm = nmse(pred, y[task][split], inv[task], active)
                df = float(np.max(np.abs(nm - np.array(rec[key]))))
                maxd = max(maxd, df)
                if df > 1e-10 or bool(np.all(nm <= gate)) != bool(rec[flag]):
                    qb.append([rid, split, df])
        else:
            if group.startswith("PARTIAL_"):
                effective_wiring = float(sum(np.sum(np.abs(d["w0"] + d[f"U_{t}"] @ d[f"V_{t}"])) for t in TASKS))
            else:
                effective_wiring = float(2.0 * np.sum(np.abs(d["w0"])))
            if abs(effective_wiring - float(rec["effective_task_wiring_l1_sum"])) > 1e-10:
                qb.append([rid, "effective_wiring"])
            for task in TASKS:
                if group.startswith("PARTIAL_"):
                    wt = d["w0"] + d[f"U_{task}"] @ d[f"V_{task}"]
                else:
                    wt = d["w0"]
                for split, key, flag in [("validation", "val_nmse", "val_pass"), ("test", "test_nmse", "test_pass")]:
                    pred = kernel_forward(x_task[task][split], wt, d["c"], horizon, "A2")
                    nm = nmse(pred, y[task][split], inv[task], active)
                    df = float(np.max(np.abs(nm - np.array(rec["final_by_task"][task][key]))))
                    maxd = max(maxd, df)
                    if df > 1e-10 or bool(np.all(nm <= gate)) != bool(rec["final_by_task"][task][flag]):
                        qb.append([rid, task, split, df])
    check("checkpoint_quality_wiring_and_factorization_replay", len(qb) == 0 and maxd <= 1e-10, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    rec_by_key = {(r["group"], int(r["seed"])): r for r in recs.values()}
    per_seed = {}
    for s in cfg["model_seeds"]:
        seed = int(s)
        A = rec_by_key[("DEDICATED_A", seed)]
        B = rec_by_key[("DEDICATED_B", seed)]
        ded_avg = 0.5 * (A["final_test_mean"] + B["final_test_mean"])
        ded_wire = float(A["physical_wiring_l1_sum"] + B["physical_wiring_l1_sum"])
        ded_params = int(A["params"] + B["params"])
        entry = {
            "dedicated_A_test_mean": A["final_test_mean"], "dedicated_B_test_mean": B["final_test_mean"],
            "dedicated_avg": ded_avg, "dedicated_total_params": ded_params,
            "dedicated_total_wiring_abs": ded_wire,
            "dedicated_task_pass_count": int(A["final_test_pass"]) + int(B["final_test_pass"]),
        }
        for group in cfg["groups"]:
            if group in ("DEDICATED_A", "DEDICATED_B"):
                continue
            S = rec_by_key[(group, seed)]
            sh_a, sh_b = S["final_by_task"]["taskA"]["test_mean"], S["final_by_task"]["taskB"]["test_mean"]
            sh_avg = 0.5 * (sh_a + sh_b)
            entry[group] = {
                "A_test_mean": sh_a, "B_test_mean": sh_b, "avg_test_mean": sh_avg,
                "ratio_over_dedicated_avg": sh_avg / max(ded_avg, 1e-300),
                "params": int(S["params"]),
                "physical_wiring_l1_sum": float(S["physical_wiring_l1_sum"]),
                "effective_task_wiring_l1_sum": float(S["effective_task_wiring_l1_sum"]),
                "both_test_pass": bool(S["final_by_task"]["taskA"]["test_pass"] and S["final_by_task"]["taskB"]["test_pass"]),
                "task_pass_count": int(S["final_by_task"]["taskA"]["test_pass"]) + int(S["final_by_task"]["taskB"]["test_pass"]),
            }
        per_seed[str(seed)] = entry
    ded_pass = sum(per_seed[str(int(s))]["dedicated_task_pass_count"] for s in cfg["model_seeds"])
    ded_params = int(per_seed[str(int(cfg["model_seeds"][0]))]["dedicated_total_params"])
    ded_wire_med = float(statistics.median([per_seed[str(int(s))]["dedicated_total_wiring_abs"] for s in cfg["model_seeds"]]))
    summary = {}
    for group in ("FULL_SHARED", "PARTIAL_R1", "PARTIAL_R2", "PARTIAL_R4"):
        ratios = [per_seed[str(int(s))][group]["ratio_over_dedicated_avg"] for s in cfg["model_seeds"]]
        pass_count = sum(per_seed[str(int(s))][group]["task_pass_count"] for s in cfg["model_seeds"])
        params = int(per_seed[str(int(cfg["model_seeds"][0]))][group]["params"])
        wire_med = float(statistics.median([per_seed[str(int(s))][group]["physical_wiring_l1_sum"] for s in cfg["model_seeds"]]))
        eff_wire_med = float(statistics.median([per_seed[str(int(s))][group]["effective_task_wiring_l1_sum"] for s in cfg["model_seeds"]]))
        quality = bool(pass_count >= ded_pass and float(statistics.median(ratios)) <= float(cfg["quality_ratio_threshold"]))
        resource = bool(params <= (1.0 - float(cfg["resource_reduction_fraction"])) * ded_params and wire_med <= (1.0 - float(cfg["resource_reduction_fraction"])) * ded_wire_med)
        summary[group] = {
            "task_pass_count": int(pass_count), "median_ratio_over_dedicated_avg": float(statistics.median(ratios)),
            "ratio_values": [float(v) for v in ratios], "params": params,
            "median_physical_wiring_l1_sum": wire_med, "median_effective_task_wiring_l1_sum": eff_wire_med,
            "quality_non_inferior": quality, "resource_reduction": resource, "group_supported": bool(quality and resource),
        }
    primary = "H06_PARTIAL_SHARING_SUPPORTED" if summary["PARTIAL_R2"]["group_supported"] else "H06_PARTIAL_SHARING_NOT_SUPPORTED"
    verdicts = {"primary": primary}
    for group in ("PARTIAL_R1", "PARTIAL_R2", "PARTIAL_R4", "FULL_SHARED"):
        verdicts[group] = ("H06_" + group + "_SHARING_SUPPORTED") if summary[group]["group_supported"] else ("H06_" + group + "_SHARING_NOT_SUPPORTED")
    vb = []
    if ana["per_seed"] != per_seed or ana["summary"] != summary or ana["verdicts"] != verdicts:
        vb.append("result_recompute")
    if ana["baseline"] != {"dedicated_task_pass_count": int(ded_pass), "dedicated_total_params": ded_params, "dedicated_total_wiring_abs_median": ded_wire_med}:
        vb.append("baseline")
    if ana["new_learning_attempts"] != 18 or ana["prior_learning_attempts"] != 1901 or ana["cumulative_learning_attempts"] != 1919 or ana["global_learning_run_cap"] != 2000:
        vb.append("ledger")
    check("analysis_verdicts_and_ledger_recomputed", len(vb) == 0, f"primary={primary} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_partial_sharing_v2", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 18,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
