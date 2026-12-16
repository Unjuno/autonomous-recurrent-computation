"""Independent consistency verification v2 for ARC-AOS Phase 1 diagnostic v1.

The frozen v1 verifier failed on two verifier-only bugs: (1) it compared
Windows backslash checkpoint paths against the published archive manifest's
POSIX paths, and (2) it expected 36 proxy pair rows instead of the actual 72
(12 cells x 3 seeds x 2 baselines; 36 pairs per comparator).  The v1 FAIL is
preserved in verification_v1_fail.{json,csv}.  This v2 changes only those two
checks; it does not alter any diagnostic output, frozen input, or decision.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phase1_diagnostic import (  # noqa: E402
    CONFIG_PATH, DEFAULT_ARCHIVE, EXP_OUT, FAMILIES, MANIFEST_PATH, METHODS,
    check_count, median, proxy_cost, text_hash, raw_hash,
)

EXPLORATION_CONFIG = ROOT / "configs" / "phase1_v1.json"
EXPLORATION_SELECTION = ROOT / "experiments" / "phase_01_exploration" / "selection.json"


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_verification(config: dict, archive: Path) -> int:
    started = time.perf_counter()
    rows = []

    def check(name, ok, details=""):
        rows.append({"check": name, "status": "PASS" if bool(ok) else "FAIL", "details": details})

    def finish(extra=None):
        status = "PASS" if rows and all(r["status"] == "PASS" for r in rows) else "FAIL"
        EXP_OUT.mkdir(parents=True, exist_ok=True)
        with (EXP_OUT / "verification.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["check", "status", "details"])
            w.writeheader()
            w.writerows(rows)
        payload = {
            "study": "ARC-AOS", "version": "phase1_diag_v1", "status": status,
            "checks": len(rows), "failed": [r for r in rows if r["status"] == "FAIL"],
            "seconds": time.perf_counter() - started, "numpy": np.__version__,
            "precision": "float64", "new_learning_attempts": 0,
            "task_training_performed_by_verifier": False,
        }
        if extra:
            payload.update(extra)
        (EXP_OUT / "verification.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps(payload), flush=True)
        return 0 if status == "PASS" else 1

    if not MANIFEST_PATH.exists():
        check("manifest_exists", False, str(MANIFEST_PATH))
        return finish()
    manifest = json.loads(MANIFEST_PATH.read_text())
    mism = [rel for rel, h in manifest["text_files"].items()
            if not (REPO / rel).exists() or text_hash(REPO / rel) != h]
    check("manifest_text_hashes", not mism, ";".join(mism))
    binmism = []
    for rel, h in manifest["binary_files"].items():
        if rel == "data/explore.npz":
            p = archive / "data" / "explore.npz"
        else:
            p = ROOT / "experiments" / "phase_01_exploration" / rel
        if not p.exists() or raw_hash(p) != h:
            binmism.append(rel)
    check("manifest_binary_hashes", not binmism, ";".join(binmism))

    # Archive integrity: every file in the published archive manifest is unchanged.
    archive_manifest_path = ROOT / "experiments" / "phase_01_exploration" / "archive_manifest.csv"
    archive_rows = load_csv(archive_manifest_path)
    changed = []
    for row in archive_rows:
        p = archive / row["relative_path"]
        if not p.exists() or p.stat().st_size != int(row["bytes"]) or raw_hash(p) != row["sha256"]:
            changed.append(row["relative_path"])
    check("exploration_archive_files_unchanged", not changed,
          f"files_checked={len(archive_rows)} changed={len(changed)}")
    record_paths = sorted((archive / "records").glob("*.json"))
    ckpt_count = sum(1 for _ in (archive / "checkpoints").rglob("*.npz"))
    check("no_new_learning_artifacts", len(record_paths) == 180 and ckpt_count == 4860,
          f"records={len(record_paths)} checkpoints={ckpt_count}")
    manifest_records = json.loads(MANIFEST_PATH.read_text())
    check("manifest_zero_new_learning_declared",
          manifest_records.get("new_learning_attempts") == 0 and
          manifest_records.get("exploration_records_count") == 180)

    records = [json.loads(p.read_text()) for p in record_paths]
    check("all_180_records_ok_full_cap",
          len(records) == 180 and all(r["status"] == "ok" and r["updates_completed"] == 6000 for r in records))
    selection = json.loads(EXPLORATION_SELECTION.read_text())
    check("phase1_original_gate_still_fail",
          selection.get("exploratory_gate") == "FAIL" and selection.get("selected_cell") is None,
          f"gate={selection.get('exploratory_gate')} selected={selection.get('selected_cell')}")

    # Independent recomputation of all OLS fits.
    saved_fits = {r["run_id"]: r for r in load_csv(EXP_OUT / "history_fits.csv")}
    fit_errors = []
    valid_fits = 0
    for r in records:
        hist = sorted(r["history"], key=lambda h: int(h["update"]))
        u = np.array([h["update"] for h in hist], dtype=float)
        c = np.array([h["cpu"] for h in hist], dtype=float)
        n = np.diff(u)
        dc = np.diff(c)
        X = np.column_stack([np.ones(len(n)), n])
        coef = np.linalg.lstsq(X, dc, rcond=None)[0]
        a, b = float(coef[0]), float(coef[1])
        pred = X @ coef
        r2 = 1.0 - float(np.sum((dc - pred) ** 2)) / float(np.sum((dc - dc.mean()) ** 2))
        s = saved_fits.get(r["run_id"])
        if s is None:
            fit_errors.append(f"{r['run_id']}:missing")
            continue
        if (abs(a - float(s["a_per_check"])) > 1e-10 or abs(b - float(s["b_per_update"])) > 1e-10
                or abs(r2 - float(s["r2"])) > 1e-10 or int(s["valid_fit"]) != int(a > 0 and b > 0 and r2 > 0.5)):
            fit_errors.append(r["run_id"])
        if a > 0 and b > 0 and r2 > 0.5:
            valid_fits += 1
    check("history_ols_fits_recomputed", not fit_errors and len(saved_fits) == 180,
          f"errors={len(fit_errors)} valid={valid_fits}")

    # Microbenchmark schema, exact fixed design, finite arithmetic, and ratios.
    micro = load_csv(EXP_OUT / "microbench.csv")
    design = {(m, cw, f) for m in config["microbench"]["methods"]
              for cw in config["microbench"]["widths"]
              for f in config["microbench"]["families"]}
    actual_design = {(r["method"], int(r["cell_width"]), r["family"]) for r in micro}
    mb_errors = []
    if len(micro) != 20 or actual_design != design:
        mb_errors.append("design")
    by_m = {(r["method"], int(r["cell_width"]), r["family"]): r for r in micro}
    for r in micro:
        for k in ("step_cpu_s", "basis_cpu_s", "eval_2416_cpu_s", "diag32_cached_cpu_s",
                  "serialize_cpu_s", "check_components_sum_s"):
            if not (float(r[k]) > 0 and math.isfinite(float(r[k]))):
                mb_errors.append(f"{r['method']}_{r['cell_width']}_{r['family']}:{k}")
        if abs(float(r["basis_share_of_step"]) - float(r["basis_cpu_s"]) / float(r["step_cpu_s"])) > 1e-10:
            mb_errors.append("basis_share")
        if abs(float(r["check_components_sum_s"]) - (
                float(r["eval_2416_cpu_s"]) + float(r["diag32_cached_cpu_s"])
                + float(r["serialize_cpu_s"]))) > 1e-12:
            mb_errors.append("components_sum")
        base = by_m[("A0", int(r["cell_width"]), r["family"])]
        if abs(float(r["step_ratio_vs_A0"]) - float(r["step_cpu_s"]) / float(base["step_cpu_s"])) > 1e-10:
            mb_errors.append("step_ratio")
        if not int(r["seed"]) == int(config["microbench"]["seed"]):
            mb_errors.append("seed")
    # Checkpoint hashes in microbench must match archive manifest entries.
    manifest_hash = {row["relative_path"]: row["sha256"] for row in archive_rows}
    for r in micro:
        rel = str(r["checkpoint"]).replace("\\", "/")
        if manifest_hash.get(rel) != r["checkpoint_sha256"]:
            mb_errors.append(f"ckpt_hash:{r['checkpoint']}")
    check("microbench_fixed_design_and_arithmetic", not mb_errors, ";".join(mb_errors[:10]))

    # Independent proxy recomputation from verified fits and records.
    schedule = [int(v) for v in json.loads(EXPLORATION_CONFIG.read_text())["evaluation_updates"]]
    rec_by = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r for r in records}
    fit_by = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r for r in saved_fits.values()}
    saved_proxy = load_csv(EXP_OUT / "proxy_pairs.csv")
    saved_proxy_by = {(int(r["cell_width"]), r["family"], int(r["seed"]), r["baseline"]): r
                      for r in saved_proxy}
    seeds = [int(s) for s in config["seeds"]]
    proxy_errors = []
    proxy_pass = 0
    for cw in config["widths"]:
        for fam in config["families"]:
            cell_cond = {}
            cell_runs = {m: [rec_by[(m, cw, fam, s)] for s in seeds] for m in METHODS}
            a2_ok = all(r["status"] == "ok" and r["updates_completed"] == 6000
                        and r["first_hit_update"] is not None and r["final_val_pass"]
                        for r in cell_runs["A2"])
            cell_cond["a2"] = a2_ok
            for b in ("A0", "A4"):
                lbs = []
                for r in cell_runs[b]:
                    if r["status"] == "ok" and r["first_hit_update"] is not None:
                        lbs.append(float(r["first_hit_update"]))
                    elif r["status"] == "ok" and r["first_hit_update"] is None:
                        lbs.append(6000.0)
                    else:
                        lbs.append(0.0)
                cell_cond[f"lb_{b}"] = median(lbs) >= 2000
                pairs = []
                for seed in seeds:
                    a2 = rec_by[("A2", cw, fam, seed)]
                    acc = rec_by[(b, cw, fam, seed)]
                    fa2 = fit_by[("A2", cw, fam, seed)]
                    fb = fit_by[(b, cw, fam, seed)]
                    if not (a2["status"] == "ok" and a2["updates_completed"] == 6000
                            and a2["first_hit_update"] is not None and a2["final_val_pass"]
                            and acc["status"] == "ok" and acc["updates_completed"] == 6000):
                        ratio, cert = math.inf, False
                    else:
                        num = (float(fb["cpu0"]) + float(fb["a_per_check"])
                               * check_count(int(a2["first_hit_update"]), schedule)
                               + float(fb["b_per_update"]) * int(a2["first_hit_update"]))
                        ref_u = (int(acc["first_hit_update"]) if acc["first_hit_update"] is not None else 6000)
                        den = (float(fb["cpu0"]) + float(fb["a_per_check"])
                               * check_count(ref_u, schedule)
                               + float(fb["b_per_update"]) * ref_u)
                        ratio = num / den
                        cert = (ratio < 1.0) if acc["first_hit_update"] is not None else (ratio <= 1.0)
                    pairs.append((ratio, cert))
                    sp = saved_proxy_by.get((cw, fam, seed, b))
                    if sp is None:
                        proxy_errors.append(f"missing:{cw}:{fam}:{seed}:{b}")
                    else:
                        saved_ratio = (math.inf if sp["proxy_ratio"] == "inf" else float(sp["proxy_ratio"]))
                        if (not math.isclose(ratio, saved_ratio, rel_tol=1e-10, abs_tol=1e-12)
                                or int(sp["proxy_certified_cheaper"]) != int(cert)):
                            proxy_errors.append(f"mismatch:{cw}:{fam}:{seed}:{b}")
                med = median([p[0] for p in pairs])
                wins = sum(1 for p in pairs if p[1])
                cell_cond[f"wins_{b}"] = wins >= 2
                cell_cond[f"med_{b}"] = med <= 0.70
            if all(cell_cond.values()):
                proxy_pass += 1
    check("proxy_pairs_and_cells_recomputed", not proxy_errors and len(saved_proxy) == 72,
          f"errors={len(proxy_errors)} rows={len(saved_proxy)} proxy_pass_cells={proxy_pass}")

    diag = json.loads((EXP_OUT / "diagnostic.json").read_text())
    # Recompute median update ratio from saved fits.
    ratios = []
    for cw in config["widths"]:
        for fam in config["families"]:
            for seed in seeds:
                ratios.append(float(fit_by[("A2", cw, fam, seed)]["b_per_update"]) /
                              float(fit_by[("A0", cw, fam, seed)]["b_per_update"]))
    med_ratio = median(ratios)
    threshold = float(config["decision_rule"]["overhead_median_update_ratio_threshold"])
    expected_verdict = (
        "INCONCLUSIVE" if valid_fits < int(config["decision_rule"]["valid_min_ols_fits"])
        or len(micro) < int(config["decision_rule"]["valid_microbench_rows"])
        else ("FUNCTION_EVALUATION_DOMINATED" if med_ratio > threshold and proxy_pass >= 1
              else "MIXED_OVERHEAD" if med_ratio > threshold else "UPDATE_LIMITED")
    )
    verdict_ok = (
        diag.get("diagnostic_verdict") == expected_verdict
        and diag.get("phase1_original_gate") == "FAIL"
        and diag.get("phase1_gate_changed") is False
        and diag.get("new_learning_attempts") == 0
        and diag.get("proxy_eligible_cells") == proxy_pass
        and math.isclose(float(diag["fitted_cost_summary"]["median_update_cpu_ratio_A2_A0"]),
                         med_ratio, rel_tol=1e-10, abs_tol=1e-12)
        and diag["stability_occupancy"]["global"]["runs"] == 180
        and diag["stability_occupancy"]["global"]["scheduled_checkpoint_rows"] == 4860
        and diag["stability_occupancy"]["global"]["nonfinite_checkpoint_rows"] == 0
    )
    check("diagnostic_decision_rule_recomputed", verdict_ok,
          f"expected={expected_verdict} saved={diag.get('diagnostic_verdict')} "
          f"median_update_ratio={med_ratio:.6f} proxy_pass={proxy_pass}")
    return finish({
        "diagnostic_verdict_recomputed": expected_verdict,
        "median_update_cpu_ratio_A2_A0_recomputed": med_ratio,
        "proxy_eligible_cells_recomputed": proxy_pass,
        "runs_retrained": 0,
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    return run_verification(config, args.archive.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
