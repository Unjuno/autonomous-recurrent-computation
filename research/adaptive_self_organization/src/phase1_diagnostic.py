"""ARC-AOS Phase 1 v1 bounded negative-result diagnostic (zero new learning).

Implements preregistration/PHASE1_DIAGNOSTIC_V1.md.  It analyzes the frozen
exploration archive only: history-based CPU component fits, replay
microbenchmarks on a fixed 20-checkpoint subset, stability/occupancy summaries,
and an optimistic equal-baseline-cost counterfactual.  It never trains a model
and never changes the Phase 1 v1 FAIL verdict.
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import csv
import hashlib
import json
import math
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from arc.core import (  # noqa: E402
    loss_grad as original_loss_grad,
    rollout as original_rollout,
)
from src.model import basis, forward, loss_grad  # noqa: E402
from src.phase1_runner import embed, family_targets  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_01_diagnostic_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_diag_v1.json"
PREREG_PATH = ROOT / "preregistration" / "PHASE1_DIAGNOSTIC_V1.md"
MANIFEST_PATH = EXP_OUT / "diagnostic_manifest.json"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_v1"
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
METHODS = ("A0", "A1", "A2", "A3", "A4")


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def median(values):
    vals = sorted(float(v) for v in values)
    if not vals:
        raise ValueError("empty median")
    n = len(vals)
    return vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def sanitize(obj):
    if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
        return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_records(archive: Path) -> list[dict]:
    records = [json.loads(p.read_text()) for p in sorted((archive / "records").glob("*.json"))]
    if len(records) != 180:
        raise ValueError(f"expected 180 records, got {len(records)}")
    return records


def fit_history(record: dict) -> dict:
    hist = sorted(record["history"], key=lambda h: int(h["update"]))
    updates = np.array([int(h["update"]) for h in hist], dtype=np.float64)
    cpus = np.array([float(h["cpu"]) for h in hist], dtype=np.float64)
    n = np.diff(updates)
    dcpu = np.diff(cpus)
    X = np.column_stack([np.ones_like(n), n])
    coef, *_ = np.linalg.lstsq(X, dcpu, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    pred = X @ coef
    ss_res = float(np.sum((dcpu - pred) ** 2))
    ss_tot = float(np.sum((dcpu - dcpu.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    valid = bool(np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0 and r2 > 0.5)
    return {
        "run_id": record["run_id"], "method": record["method"],
        "cell_width": int(record["cell_width"]), "width": int(record["width"]),
        "family": record["family"], "seed": int(record["seed"]),
        "cpu0": float(cpus[0]), "a_per_check": a, "b_per_update": b,
        "r2": r2, "rmse": math.sqrt(ss_res / len(n)), "valid_fit": int(valid),
        "fit_final_history_cpu": float(cpus[-1]),
        "reconstructed_final_cpu": float(cpus[0] + len(n) * a + 6000 * b),
    }


def check_count(update: int, schedule: list[int]) -> int:
    return sum(1 for u in schedule if 0 < u <= int(update))


def proxy_cost(fit: dict, update: int, schedule: list[int]) -> float:
    return float(fit["cpu0"] + fit["a_per_check"] * check_count(update, schedule)
                 + fit["b_per_update"] * int(update))


def proxy_decision(a2: dict, acc: dict, fit_a2: dict, fit_b: dict,
                   schedule: list[int]) -> dict:
    # Quality/status requirements are the same as the frozen v1 rules.
    if not (a2["status"] == "ok" and a2["updates_completed"] == a2["updates_cap"]
            and a2["first_hit_update"] is not None and a2["final_val_pass"]):
        return {"ratio": math.inf, "certified_cheaper": False, "kind": "uncertifiable_a2"}
    if not (acc["status"] == "ok" and acc["updates_completed"] == acc["updates_cap"]):
        return {"ratio": math.inf, "certified_cheaper": False, "kind": "baseline_incomplete"}
    num = proxy_cost(fit_b, int(a2["first_hit_update"]), schedule)
    if acc["first_hit_update"] is not None:
        den = proxy_cost(fit_b, int(acc["first_hit_update"]), schedule)
        if den <= 0 or not np.isfinite(den):
            return {"ratio": math.inf, "certified_cheaper": False, "kind": "invalid_denominator"}
        ratio = num / den
        return {"ratio": ratio, "certified_cheaper": bool(ratio < 1.0),
                "kind": "observed_hit_proxy"}
    den = proxy_cost(fit_b, 6000, schedule)
    if den <= 0 or not np.isfinite(den):
        return {"ratio": math.inf, "certified_cheaper": False, "kind": "invalid_censor_denominator"}
    ratio = num / den
    return {"ratio": ratio, "certified_cheaper": bool(ratio <= 1.0),
            "kind": "censored_baseline_proxy"}


def lower_update_endpoint(record: dict, cap: int) -> float:
    if record["status"] == "ok" and record["first_hit_update"] is not None:
        return float(record["first_hit_update"])
    if record["status"] == "ok" and record["first_hit_update"] is None:
        return float(cap)
    return 0.0


def stability_occupancy(records: list[dict]) -> dict:
    out = {"by_method": {}, "by_family_method": {}, "global": {}}
    all_hist = []
    for r in records:
        for h in r["history"]:
            all_hist.append((r, h))

    def finite_history(h: dict) -> bool:
        d = h["diagnostics"]
        vals = [h["cpu"], h["wall"], h["train_loss"], h["val_mean"], h["val_gate"]]
        vals += list(h["train_nmse"]) + list(h["val_nmse"])
        vals += [d[k] for k in ("z_abs_max", "inside3_frac", "inside15_frac",
                                "slope_min", "slope_max", "slope_neg_frac",
                                "state_abs_max", "coef_l2_total", "coef_row_l2_max",
                                "coef_row_l2_mean", "coef_min", "coef_max")]
        vals += list(d["basis_active"]) + list(d["probe_nmse"])
        return all(np.isfinite(v) for v in vals)

    out["global"] = {
        "runs": len(records), "scheduled_checkpoint_rows": len(all_hist),
        "nonfinite_checkpoint_rows": sum(1 for r, h in all_hist if not finite_history(h)),
        "status_counts": {s: sum(1 for r in records if r["status"] == s)
                          for s in sorted({r["status"] for r in records})},
        "runs_with_any_final_nonfinite": sum(
            1 for r in records
            if not all(np.isfinite(r[k][j]) for k in ("final_val_nmse", "final_test_nmse")
                       if r[k] is not None for j in range(3))),
        "lost_gate_after_hit_runs": sum(1 for r in records if r["lost_gate_after_hit"]),
    }
    for m in METHODS:
        runs = [r for r in records if r["method"] == m]
        hs = [h for r in runs for h in r["history"]]
        out["by_method"][m] = {
            "runs": len(runs), "status_ok": sum(1 for r in runs if r["status"] == "ok"),
            "first_hit": sum(1 for r in runs if r["first_hit_update"] is not None),
            "final_val_pass": sum(1 for r in runs if r["final_val_pass"]),
            "final_test_pass": sum(1 for r in runs if r["final_test_pass"]),
            "lost_gate_after_hit": sum(1 for r in runs if r["lost_gate_after_hit"]),
            "clip_fraction_median": median([r["clip_fraction"] for r in runs]),
            "clip_fraction_max": max(float(r["clip_fraction"]) for r in runs),
            "grad_norm_max": max(float(r["grad_norm_max"]) for r in runs),
            "min_inside3_frac_any_checkpoint": min(h["diagnostics"]["inside3_frac"] for h in hs),
            "min_inside15_frac_any_checkpoint": min(h["diagnostics"]["inside15_frac"] for h in hs),
            "max_z_abs_any_checkpoint": max(h["diagnostics"]["z_abs_max"] for h in hs),
            "min_slope_any_checkpoint": min(h["diagnostics"]["slope_min"] for h in hs),
            "max_slope_any_checkpoint": max(h["diagnostics"]["slope_max"] for h in hs),
            "max_slope_neg_frac_any_checkpoint": max(h["diagnostics"]["slope_neg_frac"] for h in hs),
            "max_state_abs_any_checkpoint": max(h["diagnostics"]["state_abs_max"] for h in hs),
            "max_coef_l2_any_checkpoint": max(h["diagnostics"]["coef_l2_total"] for h in hs),
            "max_coef_row_l2_any_checkpoint": max(h["diagnostics"]["coef_row_l2_max"] for h in hs),
        }
        for fam in FAMILIES:
            fruns = [r for r in runs if r["family"] == fam]
            fhs = [h for r in fruns for h in r["history"]]
            final_diag = [r["history"][-1]["diagnostics"] for r in fruns]
            out["by_family_method"][f"{m}/{fam}"] = {
                "runs": len(fruns),
                "first_hit": sum(1 for r in fruns if r["first_hit_update"] is not None),
                "final_val_pass": sum(1 for r in fruns if r["final_val_pass"]),
                "final_test_pass": sum(1 for r in fruns if r["final_test_pass"]),
                "final_inside3_median": median([d["inside3_frac"] for d in final_diag]),
                "final_inside15_median": median([d["inside15_frac"] for d in final_diag]),
                "final_slope_neg_frac_median": median([d["slope_neg_frac"] for d in final_diag]),
                "final_slope_min_median": median([d["slope_min"] for d in final_diag]),
                "final_slope_max_median": median([d["slope_max"] for d in final_diag]),
                "final_state_abs_max_median": median([d["state_abs_max"] for d in final_diag]),
                "final_coef_l2_median": median([d["coef_l2_total"] for d in final_diag]),
                "final_coef_row_l2_max_median": median([d["coef_row_l2_max"] for d in final_diag]),
                "final_basis_active_median": [
                    median([d["basis_active"][j] for d in final_diag]) for j in range(8)
                ],
                "min_inside3_any_checkpoint": min(h["diagnostics"]["inside3_frac"] for h in fhs),
                "min_inside15_any_checkpoint": min(h["diagnostics"]["inside15_frac"] for h in fhs),
                "max_z_abs_any_checkpoint": max(h["diagnostics"]["z_abs_max"] for h in fhs),
                "max_slope_neg_frac_any_checkpoint": max(h["diagnostics"]["slope_neg_frac"] for h in fhs),
            }
    return out


def time_call(fn, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.process_time()
    for _ in range(reps):
        fn()
    elapsed = time.process_time() - t0
    if not (elapsed > 0 and math.isfinite(elapsed)):
        raise RuntimeError(
            f"process_time resolution guard: elapsed={elapsed} for reps={reps}; "
            "increase fixed repetitions")
    return elapsed / reps


def run_microbench(config: dict, archive: Path, records: list[dict]) -> list[dict]:
    mb = config["microbench"]
    with np.load(archive / "data" / "explore.npz", allow_pickle=False) as z:
        raw_train = z["raw_train"]
        raw_validation = z["raw_validation"]
    by_key = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r
              for r in records}
    rows = []
    for cell_width in [int(w) for w in mb["widths"]]:
        for family in mb["families"]:
            raw_tr32 = raw_train[:32]
            raw_va32 = raw_validation[:32]
            y2416 = family_targets(raw_train, family)
            invvar = 1.0 / y2416.var(axis=0, ddof=0)
            y32 = y2416[:32]
            for method in mb["methods"]:
                seed = int(mb["seed"])
                rec = by_key[(method, cell_width, family, seed)]
                width = int(rec["width"])
                ckpt = archive / rec["final_checkpoint"]
                with np.load(ckpt, allow_pickle=False) as z:
                    ckpt_arrays = {k: z[k] for k in z.files}
                w, c = ckpt_arrays["w"], ckpt_arrays["c"]
                x32 = embed(raw_tr32, width)
                x2416 = embed(np.vstack([raw_train, raw_validation]), width)
                xva32 = embed(raw_va32, width)
                times = ACTIVE_TIMES
                if method in ("A0", "A4"):
                    step_fn = lambda: original_loss_grad(x32, y32, w, 6, times, invvar)
                    eval_fn = lambda: original_rollout(x2416, w, 6)
                else:
                    if method == "A3":
                        step_fn = lambda: loss_grad(x32, y32, w, c, 6, times, invvar,
                                                    method, compute_grad_c=False)
                    else:
                        step_fn = lambda: loss_grad(x32, y32, w, c, 6, times, invvar, method)
                    eval_fn = lambda: forward(x2416, w, c, 6, method)
                # Actual preactivation probe shape 6 x 32 x N (batch-32 cache).
                _, cache = forward(x32, w, c, 6, method, return_cache=True)
                z_probe = cache["preactivations"].copy()
                basis_fn = lambda: basis(z_probe)
                diag_fn = lambda: forward(xva32, w, c, 6, method, return_cache=True)

                def serialize_fn():
                    fd, name = tempfile.mkstemp(suffix=".npz")
                    os.close(fd)
                    try:
                        np.savez_compressed(name, **ckpt_arrays)
                    finally:
                        try:
                            os.unlink(name)
                        except OSError:
                            pass

                step_cpu = time_call(step_fn, int(mb["step_warmup"]), int(mb["step_reps"][method]))
                basis_cpu = time_call(basis_fn, int(mb["basis_warmup"]), int(mb["basis_reps"]))
                eval_cpu = time_call(eval_fn, int(mb["forward_warmup"]), int(mb["forward_reps"]))
                diag_cpu = time_call(diag_fn, int(mb["diag_warmup"]), int(mb["diag_reps"]))
                ser_cpu = time_call(serialize_fn, int(mb["serialize_warmup"]), int(mb["serialize_reps"]))
                rows.append({
                    "method": method, "cell_width": cell_width, "actual_width": width,
                    "family": family, "seed": seed, "checkpoint": rec["final_checkpoint"],
                    "checkpoint_sha256": raw_hash(ckpt),
                    "step_cpu_s": step_cpu, "basis_cpu_s": basis_cpu,
                    "basis_share_of_step": basis_cpu / step_cpu if step_cpu > 0 else float("nan"),
                    "eval_2416_cpu_s": eval_cpu, "diag32_cached_cpu_s": diag_cpu,
                    "serialize_cpu_s": ser_cpu,
                    "check_components_sum_s": eval_cpu + diag_cpu + ser_cpu,
                    "step_reps": int(mb["step_reps"][method]),
                    "basis_reps": int(mb["basis_reps"]), "forward_reps": int(mb["forward_reps"]),
                    "diag_reps": int(mb["diag_reps"]),
                    "serialize_reps": int(mb["serialize_reps"]),
                })
    # Paired step/check ratios relative to A0 at the same cell width/family/seed.
    idx = {(r["method"], r["cell_width"], r["family"]): r for r in rows}
    for r in rows:
        base = idx[("A0", r["cell_width"], r["family"])]
        r["step_ratio_vs_A0"] = r["step_cpu_s"] / base["step_cpu_s"]
        r["basis_ratio_vs_A0_step"] = r["basis_cpu_s"] / base["step_cpu_s"]
        r["eval_ratio_vs_A0"] = r["eval_2416_cpu_s"] / base["eval_2416_cpu_s"]
        r["check_components_ratio_vs_A0"] = r["check_components_sum_s"] / base["check_components_sum_s"]
    return rows


def run_diagnostic(config: dict, archive: Path) -> int:
    t_wall = time.perf_counter()
    t_cpu = time.process_time()
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    records = load_records(archive)
    # Preserve required ordering and exact schedule from the frozen config.
    from src.phase1_runner import load_config as load_exploration_config
    exploration_config = load_exploration_config()
    schedule = [int(v) for v in exploration_config["evaluation_updates"]]
    cap = int(config["update_cap"])
    if schedule[-1] != cap:
        raise ValueError("schedule cap mismatch")

    fits = [fit_history(r) for r in records]
    write_csv(EXP_OUT / "history_fits.csv", fits)

    micro = run_microbench(config, archive, records)
    write_csv(EXP_OUT / "microbench.csv", micro)

    stab = stability_occupancy(records)

    # Pairwise fitted overhead ratios for A2/A0 and A2/A4.
    fit_by = {(f["method"], f["cell_width"], f["family"], f["seed"]): f for f in fits}
    rec_by = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r for r in records}
    seeds = [int(s) for s in config["seeds"]]
    overhead_pairs = []
    for cw in [int(w) for w in config["widths"]]:
        for fam in config["families"]:
            for seed in seeds:
                fa2 = fit_by[("A2", cw, fam, seed)]
                for b in ("A0", "A4"):
                    fb = fit_by[(b, cw, fam, seed)]
                    overhead_pairs.append({
                        "cell_width": cw, "family": fam, "seed": seed, "baseline": b,
                        "b_A2": fa2["b_per_update"], "b_base": fb["b_per_update"],
                        "update_cpu_ratio": fa2["b_per_update"] / fb["b_per_update"],
                        "a_A2": fa2["a_per_check"], "a_base": fb["a_per_check"],
                        "check_cpu_ratio": fa2["a_per_check"] / fb["a_per_check"],
                    })
    med_b_ratio_A0 = median([x["update_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0"])
    med_b_ratio_A4 = median([x["update_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A4"])
    med_a_ratio_A0 = median([x["check_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0"])
    med_a_ratio_A4 = median([x["check_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A4"])

    # Optimistic equal-baseline-cost proxy pairs and cells.
    proxy_pair_rows = []
    proxy_cells = []
    for cw in [int(w) for w in config["widths"]]:
        for fam in config["families"]:
            cell_runs = {m: [rec_by[(m, cw, fam, s)] for s in seeds] for m in METHODS}
            a2_all = all(
                r["status"] == "ok" and r["updates_completed"] == r["updates_cap"]
                and r["first_hit_update"] is not None and r["final_val_pass"]
                for r in cell_runs["A2"])
            med_lb = {
                b: median([lower_update_endpoint(r, cap) for r in cell_runs[b]])
                for b in ("A0", "A4")
            }
            conditions = {
                "a2_all_seeds_hit_and_final_val_pass": bool(a2_all),
                "A0_median_update_lower_bound_ge_2000": bool(med_lb["A0"] >= 2000),
                "A4_median_update_lower_bound_ge_2000": bool(med_lb["A4"] >= 2000),
            }
            paired_summary = {}
            for b in ("A0", "A4"):
                pairs = []
                for seed in seeds:
                    a2 = rec_by[("A2", cw, fam, seed)]
                    base = rec_by[(b, cw, fam, seed)]
                    decision = proxy_decision(
                        a2, base, fit_by[("A2", cw, fam, seed)],
                        fit_by[(b, cw, fam, seed)], schedule)
                    row = {
                        "cell_width": cw, "family": fam, "seed": seed, "baseline": b,
                        "a2_first_hit_update": a2["first_hit_update"],
                        "baseline_first_hit_update": base["first_hit_update"],
                        "actual_a2_first_hit_cpu": a2["first_hit_cpu"],
                        "actual_baseline_reference_cpu": (
                            base["first_hit_cpu"] if base["first_hit_update"] is not None
                            else base["history"][-1]["cpu"]),
                        "proxy_a2_cost_at_hit": (
                            None if a2["first_hit_update"] is None else
                            proxy_cost(fit_by[(b, cw, fam, seed)], a2["first_hit_update"], schedule)),
                        "proxy_baseline_cost": proxy_cost(
                            fit_by[(b, cw, fam, seed)],
                            base["first_hit_update"] if base["first_hit_update"] is not None else cap,
                            schedule),
                        "proxy_ratio": decision["ratio"],
                        "proxy_certified_cheaper": int(decision["certified_cheaper"]),
                        "proxy_kind": decision["kind"],
                    }
                    proxy_pair_rows.append(row)
                    pairs.append({"seed": seed, **decision})
                med_bound = median([p["ratio"] for p in pairs])
                wins = sum(1 for p in pairs if p["certified_cheaper"])
                paired_summary[b] = {"pairs": pairs, "median_proxy_ratio": med_bound,
                                     "certified_cheaper_pairs": wins}
                conditions[f"{b}_proxy_certified_cheaper_ge_2_of_3"] = bool(wins >= 2)
                conditions[f"{b}_proxy_median_ratio_le_0.70"] = bool(med_bound <= 0.70)
            eligible_proxy = all(conditions.values())
            proxy_cells.append({
                "cell_width": cw, "family": fam, "eligible_under_proxy": eligible_proxy,
                "conditions": conditions, "a2_all_seeds_hit_and_final_val_pass": bool(a2_all),
                "baseline_median_update_lower_bound": med_lb,
                "paired": paired_summary,
                "worst_median_proxy_ratio": max(
                    paired_summary["A0"]["median_proxy_ratio"],
                    paired_summary["A4"]["median_proxy_ratio"]),
            })
    write_csv(EXP_OUT / "proxy_pairs.csv", proxy_pair_rows)
    (EXP_OUT / "proxy_cells.json").write_text(json.dumps(sanitize(proxy_cells), indent=2) + "\n")

    # Decision rule frozen in the preregistration/config.
    valid_fits = sum(1 for f in fits if f["valid_fit"])
    valid_micro = sum(
        1 for r in micro
        if all(np.isfinite(r[k]) for k in (
            "step_cpu_s", "basis_cpu_s", "basis_share_of_step", "eval_2416_cpu_s",
            "diag32_cached_cpu_s", "serialize_cpu_s", "check_components_sum_s"))
        and r["step_cpu_s"] > 0)
    proxy_pass_cells = sum(1 for c in proxy_cells if c["eligible_under_proxy"])
    if valid_fits < int(config["decision_rule"]["valid_min_ols_fits"]) or valid_micro < int(config["decision_rule"]["valid_microbench_rows"]):
        verdict = "INCONCLUSIVE"
    elif med_b_ratio_A0 > float(config["decision_rule"]["overhead_median_update_ratio_threshold"]):
        verdict = ("FUNCTION_EVALUATION_DOMINATED" if proxy_pass_cells >= 1
                   else "MIXED_OVERHEAD")
    else:
        verdict = "UPDATE_LIMITED"

    adaptive_micro = [r for r in micro if r["method"] in ("A1", "A2", "A3")]
    a2_micro = [r for r in micro if r["method"] == "A2"]
    payload = {
        "study": "ARC-AOS", "version": "phase1_diag_v1",
        "date": config["date"], "purpose": "bounded negative-result diagnostic",
        "phase1_original_gate": "FAIL",
        "phase1_gate_changed": False,
        "new_learning_attempts": 0,
        "learning_runs_started_total_unchanged": 180,
        "update_cap_existing_runs": cap,
        "diagnostic_verdict": verdict,
        "valid_ols_fits": valid_fits, "valid_microbench_rows": valid_micro,
        "all_proxy_pairs": len(proxy_pair_rows),
        "proxy_eligible_cells": proxy_pass_cells,
        "original_eligible_cells": 0,
        "fitted_cost_summary": {
            "median_update_cpu_ratio_A2_A0": med_b_ratio_A0,
            "median_update_cpu_ratio_A2_A4": med_b_ratio_A4,
            "median_check_cpu_ratio_A2_A0": med_a_ratio_A0,
            "median_check_cpu_ratio_A2_A4": med_a_ratio_A4,
            "update_ratio_range_A2_A0": [
                min(x["update_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0"),
                max(x["update_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0")],
            "check_ratio_range_A2_A0": [
                min(x["check_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0"),
                max(x["check_cpu_ratio"] for x in overhead_pairs if x["baseline"] == "A0")],
            "median_r2_all_runs": median([f["r2"] for f in fits]),
            "min_r2_all_runs": min(f["r2"] for f in fits),
            "median_reconstruction_error": median([
                abs(f["reconstructed_final_cpu"] - f["fit_final_history_cpu"]) for f in fits]),
        },
        "microbench_summary": {
            "adaptive_step_basis_share_median": median([r["basis_share_of_step"] for r in adaptive_micro]),
            "a2_step_basis_share_median": median([r["basis_share_of_step"] for r in a2_micro]),
            "a2_step_basis_share_range": [
                min(r["basis_share_of_step"] for r in a2_micro),
                max(r["basis_share_of_step"] for r in a2_micro)],
            "a2_step_ratio_vs_A0_median": median([r["step_ratio_vs_A0"] for r in a2_micro]),
            "a2_step_ratio_vs_A0_range": [
                min(r["step_ratio_vs_A0"] for r in a2_micro),
                max(r["step_ratio_vs_A0"] for r in a2_micro)],
            "a2_basis_ratio_vs_A0_step_median": median([r["basis_ratio_vs_A0_step"] for r in a2_micro]),
            "a2_check_components_ratio_vs_A0_median": median([
                r["check_components_ratio_vs_A0"] for r in a2_micro]),
            "a2_check_components_ratio_vs_A0_range": [
                min(r["check_components_ratio_vs_A0"] for r in a2_micro),
                max(r["check_components_ratio_vs_A0"] for r in a2_micro)],
        },
        "stability_occupancy": stab,
        "overhead_pairs": overhead_pairs,
        "proxy_cells_summary": [
            {
                "cell_width": c["cell_width"], "family": c["family"],
                "eligible_under_proxy": c["eligible_under_proxy"],
                "conditions": c["conditions"],
                "median_proxy_ratio": {
                    b: c["paired"][b]["median_proxy_ratio"] for b in ("A0", "A4")},
                "certified_cheaper_pairs": {
                    b: c["paired"][b]["certified_cheaper_pairs"] for b in ("A0", "A4")},
            } for c in proxy_cells
        ],
        "interpretation_note": (
            "Explanatory diagnostic only; zero new learning attempts. Proxy costs are "
            "hypothetical equal-baseline-cost substitutions, not actual performance. "
            "The Phase 1 v1 exploratory gate remains FAIL and no confirmation/Phase 2 "
            "is authorized."),
        "runtime": {
            "wall_seconds": time.perf_counter() - t_wall,
            "process_cpu_seconds": time.process_time() - t_cpu,
            "temporary_serialization_files_outside_archive": True,
        },
    }
    (EXP_OUT / "diagnostic.json").write_text(json.dumps(sanitize(payload), indent=2) + "\n")
    print(json.dumps({
        "diagnostic_verdict": verdict,
        "valid_ols_fits": valid_fits, "valid_microbench_rows": valid_micro,
        "proxy_eligible_cells": proxy_pass_cells,
        "median_update_cpu_ratio_A2_A0": round(med_b_ratio_A0, 3),
        "median_check_cpu_ratio_A2_A0": round(med_a_ratio_A0, 3),
        "a2_step_basis_share_median": round(median([r["basis_share_of_step"] for r in a2_micro]), 3),
        "runtime_cpu_s": round(payload["runtime"]["process_cpu_seconds"], 2),
    }), flush=True)
    return 0


def manifest_inputs() -> list[Path]:
    return [
        PREREG_PATH, CONFIG_PATH, ROOT / "src" / "phase1_diagnostic.py",
        ROOT / "src" / "phase1_diagnostic_verify.py",
        ROOT / "src" / "model.py", REPO / "arc" / "core.py",
        ROOT / "experiments" / "phase_01_exploration" / "selection.json",
        ROOT / "experiments" / "phase_01_exploration" / "analysis.json",
        ROOT / "experiments" / "phase_01_exploration" / "verification.json",
        ROOT / "experiments" / "phase_01_exploration" / "runs.csv",
        ROOT / "experiments" / "phase_01_exploration" / "histories.csv",
        ROOT / "experiments" / "phase_01_exploration" / "archive_manifest.csv",
    ]


def freeze(archive: Path) -> int:
    if (EXP_OUT / "diagnostic.json").exists():
        raise SystemExit("refusing to freeze after diagnostic outputs exist")
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    data_path = archive / "data" / "explore.npz"
    manifest = {
        "study": "ARC-AOS", "version": "phase1_diag_v1",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "Freeze negative-result diagnostic plan, config, scripts and inputs before execution",
        "hash_convention": "text files: SHA256 of CRLF-to-LF canonical bytes; binary dataset/archive manifest: raw bytes",
        "text_files": {str(p.relative_to(REPO)).replace("\\", "/"): text_hash(p)
                       for p in manifest_inputs()},
        "binary_files": {
            "archive_manifest.csv": raw_hash(ROOT / "experiments" / "phase_01_exploration" / "archive_manifest.csv"),
            "data/explore.npz": raw_hash(data_path),
        },
        "new_learning_attempts": 0,
        "exploration_records_count": len(list((archive / "records").glob("*.json"))),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    config = json.loads(CONFIG_PATH.read_text())
    archive = args.archive.resolve()
    if args.freeze:
        return freeze(archive)
    if not MANIFEST_PATH.exists():
        raise SystemExit("diagnostic manifest missing; run --freeze before diagnostic execution")
    return run_diagnostic(config, archive)


if __name__ == "__main__":
    raise SystemExit(main())
