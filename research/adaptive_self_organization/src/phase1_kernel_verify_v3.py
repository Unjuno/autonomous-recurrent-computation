"""Independent post-run verifier v3 for ARC-AOS Phase 1 kernel v1.

Frozen v1 verifier and both prior FAIL artifacts (v1 and v2) are preserved.
Version 2 fixed the prior-state diagnostic verdict field name
(``diagnostic_verdict``).  Version 3 adds the published ``raw_ratio`` key to
verifier-side paired decisions so full paired-dictionary comparison in the
confirmation/major recomputation has the same schema; all scientific checks,
tolerances, thresholds, numerical values and decisions are unchanged.
Checks provenance hashes, frozen prior v1/diagnostic state, dataset
regeneration, complete exploration grid and checkpoint records, kernel
equivalence on new checkpoints, replay of final and first-hit
validation/test metrics, independent recomputation of exploration
selection/confirmation decisions, and the learning ledger.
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
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from arc.core import rollout as original_rollout  # noqa: E402
from src.model import forward as dense_forward  # noqa: E402
from src.model import loss_grad as dense_loss_grad  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402
from src.model_kernel_v1 import loss_grad as kernel_loss_grad  # noqa: E402

EXP_OUT = ROOT / "experiments" / "phase_01_kernel_v1"
CONFIG_PATH = ROOT / "configs" / "phase1_kernel_v1.json"
MANIFEST_PATH = EXP_OUT / "kernel_manifest.json"
V1_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_v1"
DEFAULT_ARCHIVE = Path.home() / "ARC_Library" / "ARC_AOS_phase1_kernel_v1"
V1_CONFIG_PATH = ROOT / "configs" / "phase1_v1.json"
V1_MANIFEST_PATH = ROOT / "experiments" / "phase_01_exploration" / "phase1_manifest.json"
V1_ARCHIVE_MANIFEST = ROOT / "experiments" / "phase_01_exploration" / "archive_manifest.csv"
DIAG_MANIFEST_PATH = ROOT / "experiments" / "phase_01_diagnostic_v1" / "diagnostic_manifest.json"
DIAG_JSON = ROOT / "experiments" / "phase_01_diagnostic_v1" / "diagnostic.json"
V1_SELECTION = ROOT / "experiments" / "phase_01_exploration" / "selection.json"
ACTIVE_TIMES = np.array([1, 3, 5], dtype=np.int64)
HORIZON = 6
GATE = 0.01
FAMILIES = ("polynomial", "nonpolynomial", "recurrent", "mixed")
METHODS = ("A0", "A1", "A2", "A3", "A4")
REPLAY_TOL = 1e-12
TARGET_TOL = 1e-15


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def raw_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def median(values):
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        raise ValueError("empty median")
    if n % 2:
        return vals[n // 2]
    return 0.5 * (vals[n // 2 - 1] + vals[n // 2])


def independent_targets(raw: np.ndarray, family: str) -> np.ndarray:
    u, v = raw[:, 0], raw[:, 1]
    old, cur = 0.5 * v, 0.5 * u
    rs = []
    for _ in range(6):
        nxt = 0.7 * cur + 0.2 * old + 0.2 * cur * old
        old, cur = cur, nxt
        rs.append(cur)
    if family == "polynomial":
        return np.column_stack([0.5 * u * u, 0.5 * u * v, 0.5 * u * u * u])
    if family == "nonpolynomial":
        return np.column_stack([0.5 * np.sin(np.pi * u), 0.5 * np.abs(v),
                                0.5 * u / (1.0 + v * v)])
    if family == "recurrent":
        return np.column_stack([rs[1], rs[3], rs[5]])
    if family == "mixed":
        return np.column_stack([0.5 * u * u, 0.5 * np.sin(np.pi * u), rs[5]])
    raise ValueError(family)


def embed(raw: np.ndarray, width: int) -> np.ndarray:
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    signs = np.where(np.diag(r) >= 0, 1.0, -1.0)
    return q * signs


def initial_c(kind: str, width: int, seed: int) -> np.ndarray:
    if kind in ("A0", "A4"):
        return np.zeros((0, 8), dtype=np.float64)
    if kind == "A1":
        return np.zeros((1, 8), dtype=np.float64)
    if kind == "A2":
        return np.zeros((width, 8), dtype=np.float64)
    if kind == "A3":
        return np.random.default_rng(seed + 300000).normal(0.0, 0.05, (width, 8))
    raise ValueError(kind)


def nmse_outputs(pred, target, invvar):
    residual = pred[:, ACTIVE_TIMES] - target
    return np.mean(residual * residual, axis=0) * invvar


def evaluate_split(x, target, invvar, w, c, method):
    if method in ("A0", "A4"):
        pred = original_rollout(x, w, HORIZON)
    else:
        pred = kernel_forward(x, w, c, HORIZON, method)
    return nmse_outputs(pred, target, invvar)


def close_obj(a, b, tol=1e-12, path="root"):
    """Recursive comparison tolerating tiny float rounding and inf strings."""
    def norm_inf(x):
        if isinstance(x, str) and x in ("inf", "-inf", "nan"):
            return float(x)
        return x
    a, b = norm_inf(a), norm_inf(b)
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, f"{path}: keys differ {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            if k == "run_ids":
                if a[k] != b[k]:
                    return False, f"{path}.{k}: run_ids differ"
                continue
            ok, msg = close_obj(a[k], b[k], tol, f"{path}.{k}")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            ok, msg = close_obj(x, y, tol, f"{path}[{i}]")
            if not ok:
                return False, msg
        return True, "ok"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, bool) or isinstance(b, bool):
            return (a == b), "ok" if a == b else f"{path}: {a} != {b}"
        if math.isinf(float(a)) or math.isinf(float(b)) or math.isnan(float(a)) or math.isnan(float(b)):
            return (str(a) == str(b) or (math.isinf(float(a)) and math.isinf(float(b)) and
                    (float(a) > 0) == (float(b) > 0))), f"{path}: nonfinite {a} vs {b}"
        if abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b))):
            return True, "ok"
        return False, f"{path}: {a} != {b}"
    return (a == b), "ok" if a == b else f"{path}: {a!r} != {b!r}"


def run_is_valid(r):
    return r["status"] == "ok" and r["updates_completed"] == r["updates_cap"]


def paired_decision(a2, base, require_test=False):
    if require_test:
        a2_ok = (run_is_valid(a2) and a2["first_hit_update"] is not None
                 and bool(a2["final_test_pass"]))
    else:
        a2_ok = (run_is_valid(a2) and a2["first_hit_update"] is not None
                 and bool(a2["final_val_pass"]))
    if not a2_ok:
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "uncertifiable_a2", "raw_ratio": None}
    c_a = float(a2["first_hit_cpu"])
    if base["status"] != "ok" and base["first_hit_update"] is None:
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "baseline_failure_before_gate", "raw_ratio": None}
    if not run_is_valid(base):
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "baseline_incomplete", "raw_ratio": None}
    if base["first_hit_update"] is not None:
        c_b = float(base["first_hit_cpu"])
        if not (c_b > 0 and math.isfinite(c_b)):
            return {"upper_bound": math.inf, "certified_cheaper": False,
                    "kind": "invalid_baseline_timing", "raw_ratio": None}
        ratio = c_a / c_b
        return {"upper_bound": ratio, "certified_cheaper": bool(ratio < 1.0),
                "kind": "observed", "raw_ratio": ratio}
    d_b = float(base["final_cpu"])
    if not (d_b > 0 and math.isfinite(d_b)):
        return {"upper_bound": math.inf, "certified_cheaper": False,
                "kind": "invalid_censor_endpoint", "raw_ratio": None}
    upper = c_a / d_b
    return {"upper_bound": upper, "certified_cheaper": bool(upper <= 1.0),
            "kind": "baseline_administratively_censored", "raw_ratio": None}


def lower_update_endpoint(run, cap):
    if run["status"] == "ok" and run["first_hit_update"] is not None:
        return float(run["first_hit_update"])
    if run["status"] == "ok" and run["first_hit_update"] is None:
        return float(cap)
    return 0.0


def compute_explore_selection(records, config):
    cap = int(config["updates"])
    by_id = {(r["method"], int(r["cell_width"]), r["family"], int(r["seed"])): r for r in records}
    seeds = [int(s) for s in config["model_seeds"]["explore"]]
    candidates = []
    for cw in [int(w) for w in config["widths"]]:
        for family in config["families"]:
            run_map = {m: [by_id[(m, cw, family, s)] for s in seeds if (m, cw, family, s) in by_id]
                       for m in METHODS}
            a2 = run_map["A2"]
            a2_all = len(a2) == len(seeds) and all(
                run_is_valid(r) and r["first_hit_update"] is not None and r["final_val_pass"]
                for r in a2)
            med_lower, censor_counts = {}, {}
            for b in ("A0", "A4"):
                runs = run_map[b]
                med_lower[b] = median([lower_update_endpoint(r, cap) for r in runs]) if runs else 0.0
                censor_counts[b] = sum(1 for r in runs if r["status"] == "ok" and r["first_hit_update"] is None)
            conditions = {"a2_all_seeds_hit_and_final_val_pass": bool(a2_all),
                          "A0_median_update_lower_bound_ge_2000": bool(med_lower["A0"] >= 2000.0),
                          "A4_median_update_lower_bound_ge_2000": bool(med_lower["A4"] >= 2000.0)}
            paired = {}
            for b in ("A0", "A4"):
                pairs = []
                for s in seeds:
                    a, base = by_id.get(("A2", cw, family, s)), by_id.get((b, cw, family, s))
                    if a is None or base is None:
                        item = {"seed": s, "upper_bound": math.inf,
                                "certified_cheaper": False, "kind": "missing_run"}
                    else:
                        item = paired_decision(a, base)
                        item["seed"] = s
                    pairs.append(item)
                med = median([p["upper_bound"] for p in pairs])
                wins = sum(1 for p in pairs if p["certified_cheaper"])
                paired[b] = {"pairs": pairs, "median_upper_bound": med,
                             "certified_cheaper_pairs": wins}
                conditions[f"{b}_certified_cheaper_ge_2_of_3"] = bool(wins >= 2)
                conditions[f"{b}_median_upper_bound_le_0.70"] = bool(med <= 0.70)
            worst = max(paired["A0"]["median_upper_bound"], paired["A4"]["median_upper_bound"])
            candidates.append({
                "cell_width": cw, "family": family, "eligible": bool(all(conditions.values())),
                "conditions": conditions,
                "a2_first_hit_count": sum(1 for r in a2 if r["first_hit_update"] is not None),
                "a2_final_val_pass_count": sum(1 for r in a2 if r["final_val_pass"]),
                "baseline_median_update_lower_bound": med_lower,
                "baseline_admin_censor_counts": censor_counts,
                "paired": paired, "worst_median_ratio_upper_bound": worst,
                "ranking_key": {
                    "neg_min_censor_count": -min(censor_counts["A0"], censor_counts["A4"]),
                    "neg_sum_censor_count": -(censor_counts["A0"] + censor_counts["A4"]),
                    "neg_min_median_update_lower_bound": -min(med_lower["A0"], med_lower["A4"]),
                    "worst_median_ratio_upper_bound": worst,
                    "width": cw,
                    "family_order": FAMILIES.index(family),
                },
            })
    eligible = [c for c in candidates if c["eligible"]]
    ranked = sorted(eligible, key=lambda c: (
        c["ranking_key"]["neg_min_censor_count"],
        c["ranking_key"]["neg_sum_censor_count"],
        c["ranking_key"]["neg_min_median_update_lower_bound"],
        c["ranking_key"]["worst_median_ratio_upper_bound"],
        c["ranking_key"]["width"], c["ranking_key"]["family_order"]))
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    selected = ranked[0] if ranked else None
    return {
        "exploratory_gate": "PASS" if selected is not None else "FAIL",
        "selected_cell": None if selected is None else {
            "cell_width": selected["cell_width"], "family": selected["family"]},
        "candidates": candidates, "ranked": ranked,
    }


def compute_stage(records, config, stage, selected):
    seeds = [int(s) for s in config["model_seeds"][stage]]
    by_id = {(r["method"], int(r["seed"])): r for r in records}
    a2_runs = [by_id[("A2", s)] for s in seeds if ("A2", s) in by_id]
    success = sum(1 for r in a2_runs if r["final_test_pass"])
    summary = {}
    for m in METHODS:
        runs = [r for r in records if r["method"] == m]
        summary[m] = {"final_test_pass_count": sum(1 for r in runs if r["final_test_pass"]),
                      "first_hit_count": sum(1 for r in runs if r["first_hit_update"] is not None),
                      "status_ok": sum(1 for r in runs if r["status"] == "ok")}
    if stage == "confirm":
        min_s, min_w = int(config["confirmation_min_final_quality_successes"]), int(config["confirmation_min_paired_wins"])
    else:
        min_s, min_w = int(config["major_min_final_quality_successes"]), int(config["major_min_paired_wins"])
    threshold = float(config["relative_cost_threshold"])
    conditions = {
        f"a2_final_test_successes_ge_{min_s}": bool(success >= min_s),
        "a2_success_not_below_A0": bool(success >= summary["A0"]["final_test_pass_count"]),
        "a2_success_not_below_A4": bool(success >= summary["A4"]["final_test_pass_count"]),
    }
    paired = {}
    for b in ("A0", "A4"):
        pairs = []
        for s in seeds:
            a, base = by_id.get(("A2", s)), by_id.get((b, s))
            if a is None or base is None:
                item = {"seed": s, "upper_bound": math.inf, "certified_cheaper": False, "kind": "missing"}
            else:
                item = paired_decision(a, base, require_test=True)
                item["seed"] = s
            pairs.append(item)
        med = median([p["upper_bound"] for p in pairs])
        wins = sum(1 for p in pairs if p["certified_cheaper"])
        paired[b] = {"pairs": pairs, "median_upper_bound": med, "certified_cheaper_pairs": wins}
        conditions[f"{b}_median_upper_bound_le_{threshold}"] = bool(med <= threshold)
        conditions[f"{b}_certified_cheaper_pairs_ge_{min_w}"] = bool(wins >= min_w)
    passed = bool(all(conditions.values()) and len(records) == len(seeds) * len(METHODS)
                  and all(r["status"] == "ok" for r in records))
    return {"decision": "PASS" if passed else "FAIL", "conditions": conditions,
            "a2_final_test_successes": success, "paired": paired,
            "method_summary": summary, "selected_cell": selected, "seeds": seeds}


def verify_stage_records(stage, tokens, config, files, checks, archive, data, datasets):
    """Verify a stage's full grid, records, checkpoints and metric replays."""
    methods = METHODS
    widths = [int(w) for w in config["widths"]]
    families = list(config["families"])
    seeds = [int(s) for s in (config["model_seeds"]["explore"] if stage == "explore"
                              else config["model_seeds"][stage])]
    if stage == "explore":
        selected = None
        expected_cells = [(cw, fam) for cw in widths for fam in families]
        expected_count = len(widths) * len(families) * len(methods) * len(seeds)
    else:
        selected = tokens["selected"]
        expected_cells = [(int(selected["cell_width"]), selected["family"])]
        expected_count = len(methods) * len(seeds)
    # Recompute expected run IDs and compare records.
    by_id = {}
    expected_ids = set()
    for cw, fam in expected_cells:
        matched = int(config["matched_widths"][str(cw)])
        for method in methods:
            actual_width = matched if method == "A4" else cw
            for seed in seeds:
                run_id = f"{method}_N{cw}_{fam}_s{seed}"
                expected_ids.add(run_id)
                path = archive / stage / "records" / f"{run_id}.json"
                if not path.exists():
                    checks.append({"name": f"{stage}_record_{run_id}_exists", "pass": False,
                                   "detail": "missing record"})
                    continue
                rec = json.loads(path.read_text())
                by_id[run_id] = rec
                # stable structural checks
                ok = (rec.get("run_id") == run_id and rec.get("stage") == stage
                      and rec.get("method") == method and int(rec.get("cell_width")) == cw
                      and int(rec.get("width")) == actual_width
                      and rec.get("family") == fam and int(rec.get("seed")) == seed
                      and rec.get("status") == "ok"
                      and int(rec.get("updates_completed")) == int(config["updates"])
                      and int(rec.get("updates_cap")) == int(config["updates"])
                      and len(rec.get("history", [])) == len(config["evaluation_updates"]))
                if not ok:
                    checks.append({"name": f"{stage}_record_{run_id}_structure", "pass": False,
                                   "detail": "record metadata/status/history mismatch"})
                    continue
                # history updates, finite metrics, checkpoint existence, timing bookkeeping
                hist = rec["history"]
                updates = [int(h["update"]) for h in hist]
                ok = (updates == [int(u) for u in config["evaluation_updates"]]
                      and all(np.all(np.isfinite(h["val_nmse"])) and
                              np.all(np.isfinite(h["train_nmse"])) and
                              math.isfinite(h["cpu"]) and math.isfinite(h["wall"])
                              for h in hist)
                      and all((archive / stage / h["checkpoint"]).exists() for h in hist))
                ckpt_ok = True
                if ok:
                    c0 = hist[0]
                    with np.load(archive / stage / c0["checkpoint"], allow_pickle=False) as z0:
                        w0, cc0 = z0["w"], z0["c"]
                    exp_w = initial_w(actual_width, seed)
                    exp_c = initial_c(method, actual_width, seed)
                    ckpt_ok = (w0.shape == exp_w.shape and cc0.shape == exp_c.shape
                               and np.max(np.abs(w0 - exp_w)) <= 1e-14
                               and (cc0.size == 0 or np.max(np.abs(cc0 - exp_c)) <= 1e-14))
                first = rec["first_hit_update"]
                gate_states = [bool(h["val_gate"]) for h in hist]
                if first is not None:
                    first_row = next(h for h in hist if int(h["update"]) == int(first))
                    ok = ok and abs(float(rec["first_hit_cpu"]) - float(first_row["cpu"])) <= 1e-12
                    ok = ok and all(bool(np.all(np.array(h["val_nmse"]) <= GATE)) == bool(h["val_gate"])
                                    for h in hist)
                if first is not None:
                    fi = updates.index(int(first))
                    lost = any(not g for g in gate_states[fi + 1:])
                else:
                    lost = False
                ok = ok and bool(rec["lost_gate_after_hit"]) == lost
                ok = ok and float(rec["final_cpu"]) >= float(hist[-1]["cpu"]) - 1e-9
                ok = ok and all(hist[i]["cpu"] <= hist[i + 1]["cpu"] + 1e-9 and
                                hist[i]["wall"] <= hist[i + 1]["wall"] + 1e-9
                                for i in range(len(hist) - 1))
                # replay final validation/test and first-hit validation from saved checkpoints
                if ok:
                    raw_tr = data["raw_train"]; raw_va = data["raw_validation"]; raw_te = data["raw_test"]
                    y_tr = data[f"{fam}_train"]; y_va = data[f"{fam}_validation"]; y_te = data[f"{fam}_test"]
                    invvar = 1.0 / y_tr.var(axis=0, ddof=0)
                    # final checkpoint replay
                    with np.load(archive / stage / rec["final_checkpoint"], allow_pickle=False) as z:
                        wf, cf = z["w"], z["c"]
                    x_tr = embed(raw_tr, actual_width); x_va = embed(raw_va, actual_width); x_te = embed(raw_te, actual_width)
                    va_f = evaluate_split(x_va, y_va, invvar, wf, cf, method)
                    te_f = evaluate_split(x_te, y_te, invvar, wf, cf, method)
                    tr_f = evaluate_split(x_tr, y_tr, invvar, wf, cf, method)
                    ok = ok and np.max(np.abs(va_f - np.array(rec["final_val_nmse"]))) <= REPLAY_TOL
                    ok = ok and np.max(np.abs(te_f - np.array(rec["final_test_nmse"]))) <= REPLAY_TOL
                    # final train not stored as final_train_nmse? It is stored yes; check
                    ok = ok and np.max(np.abs(tr_f - np.array(rec["final_train_nmse"]))) <= REPLAY_TOL
                    ok = ok and bool(rec["final_val_pass"]) == bool(np.all(va_f <= GATE))
                    ok = ok and bool(rec["final_test_pass"]) == bool(np.all(te_f <= GATE))
                    if first is not None:
                        with np.load(archive / stage / first_row["checkpoint"], allow_pickle=False) as zf:
                            w1, c1 = zf["w"], zf["c"]
                        va_1 = evaluate_split(x_va, y_va, invvar, w1, c1, method)
                        ok = ok and np.max(np.abs(va_1 - np.array(first_row["val_nmse"]))) <= REPLAY_TOL
                        ok = ok and bool(np.all(va_1 <= GATE))
                if not ok or not ckpt_ok:
                    checks.append({"name": f"{stage}_record_{run_id}_replay", "pass": False,
                                   "detail": f"ok={ok} ckpt_ok={ckpt_ok}"})
                    continue
                tokens["stage_ok"][stage] = tokens["stage_ok"].get(stage, 0) + 1
                files["checkpoint_count"] += len(hist)
    actual_ids = set(by_id)
    grid_ok = (actual_ids == expected_ids and len(by_id) == expected_count
               and tokens["stage_ok"].get(stage, 0) == expected_count)
    checks.append({"name": f"{stage}_complete_grid_and_records", "pass": bool(grid_ok),
                   "detail": f"expected {expected_count}, verified {tokens['stage_ok'].get(stage, 0)}, records {len(by_id)}"})
    # unexpected records in stage directory
    rec_dir = archive / stage / "records"
    disk_ids = {p.stem for p in rec_dir.glob("*.json")} if rec_dir.exists() else set()
    checks.append({"name": f"{stage}_no_unexpected_records", "pass": disk_ids == expected_ids,
                   "detail": f"disk {len(disk_ids)}, expected {len(expected_ids)}"})
    return by_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=EXP_OUT)
    args = parser.parse_args()
    archive = args.archive.resolve()
    out = args.out.resolve()
    config = json.loads(CONFIG_PATH.read_text())
    v1_config = json.loads(V1_CONFIG_PATH.read_text())
    checks = []
    files = {"checkpoint_count": 0}
    tokens = {"stage_ok": {}, "selected": None}

    def add(name, ok, detail=""):
        checks.append({"name": name, "pass": bool(ok), "detail": str(detail)})

    # 1) Frozen manifest and datasets.
    manifest = json.loads(MANIFEST_PATH.read_text())
    add("manifest_version", manifest.get("version") == config["version"], manifest.get("version"))
    text_ok = True
    bad = []
    for rel, expected in manifest["text_files"].items():
        p = REPO / rel
        if not p.exists() or text_hash(p) != expected:
            text_ok = False
            bad.append(rel)
    add("manifest_text_hashes", text_ok, f"{len(manifest['text_files'])} files; bad={bad[:3]}")
    datasets = {}
    ds_ok = True
    ds_detail = []
    for stage in ("explore", "confirm", "major"):
        path = archive / "data" / f"{stage}.npz"
        ds = manifest["datasets"].get(stage)
        if not path.exists() or ds is None:
            ds_ok = False
            ds_detail.append(f"{stage}:missing")
            continue
        if raw_hash(path) != ds["sha256_raw"] or int(config["data_seeds"][stage]) != int(ds["data_seed"]):
            ds_ok = False
            ds_detail.append(f"{stage}:hash/seed")
            continue
        with np.load(path, allow_pickle=False) as d:
            data = {k: d[k] for k in d.files}
        datasets[stage] = data
        # regenerate raw uniform draws bit-exactly and targets within tolerance
        seed = int(config["data_seeds"][stage])
        rng = np.random.default_rng(seed)
        raw = rng.uniform(-1.0, 1.0, (4608, 2))
        raw_ok = (int(data["seed"]) == seed
                  and np.array_equal(data["raw_train"], raw[:2048])
                  and np.array_equal(data["raw_validation"], raw[2048:2560])
                  and np.array_equal(data["raw_test"], raw[2560:]))
        if not raw_ok:
            ds_ok = False
            ds_detail.append(f"{stage}:raw")
        else:
            tmax = 0.0
            for fam in FAMILIES:
                for split, raw_split in (("train", raw[:2048]), ("validation", raw[2048:2560]),
                                         ("test", raw[2560:])):
                    tmax = max(tmax, float(np.max(np.abs(
                        independent_targets(raw_split, fam) - data[f"{fam}_{split}"]))))
            if tmax > TARGET_TOL:
                ds_ok = False
                ds_detail.append(f"{stage}:targets {tmax}")
    add("frozen_datasets_regenerated", ds_ok, f"max target tol {TARGET_TOL}; {ds_detail}")
    fresh_ok = (set(config["data_seeds"].values()).isdisjoint(set(v1_config["data_seeds"].values()))
                and set(config["model_seeds"]["explore"]).isdisjoint(set(v1_config["model_seeds"]["explore"]))
                and len(set(config["model_seeds"]["explore"]) | set(config["model_seeds"]["confirm"]) | set(config["model_seeds"]["major"])) == 31)
    add("fresh_seeds_disjoint_from_v1", fresh_ok, "new data/model seeds; 3+8+20 unique model seeds")

    # 2) Prior v1 and diagnostic state preserved and unmodified.
    sel = json.loads(V1_SELECTION.read_text())
    diag = json.loads(DIAG_JSON.read_text())
    prior_ok = (sel.get("exploratory_gate") == "FAIL" and sel.get("selected_cell") is None
                and diag.get("diagnostic_verdict") == "FUNCTION_EVALUATION_DOMINATED"
                and int(diag.get("new_learning_attempts", 0)) == 0)
    v1m = json.loads(V1_MANIFEST_PATH.read_text())
    dm = json.loads(DIAG_MANIFEST_PATH.read_text())
    prior_hash_ok = True
    prior_bad = []
    for man in (v1m, dm):
        for rel, expected in man.get("text_files", {}).items():
            p = REPO / rel
            if not p.exists() or text_hash(p) != expected:
                prior_hash_ok = False
                prior_bad.append(rel)
    for rel, expected in dm.get("binary_files", {}).items():
        p = (V1_ARCHIVE / rel) if rel.startswith("data/") else (V1_ARCHIVE / rel)
        # archive_manifest.csv is not inside the archive; check repository copy
        if rel == "archive_manifest.csv":
            p = V1_ARCHIVE_MANIFEST
        if not p.exists() or raw_hash(p) != expected:
            prior_hash_ok = False
            prior_bad.append(rel)
    add("prior_v1_diagnostic_unchanged", prior_ok and prior_hash_ok,
        f"v1 gate FAIL, diag verdict preserved, prior hash mismatches={prior_bad[:3]}")

    # 3) Exploration stage records.
    stage = "explore"
    explore_records = verify_stage_records(stage, tokens, config, files, checks, archive, datasets[stage], datasets)
    add("explore_checkpoint_count", files["checkpoint_count"] == 180 * 27,
        f"verified replay of {files['checkpoint_count']} scheduled checkpoints")
    # independent selection recomputation and comparison to published files
    explore_ok = tokens["stage_ok"].get("explore", 0) == 180
    if explore_ok:
        recs = list(explore_records.values())
        comp = compute_explore_selection(recs, config)
        pub_sel = json.loads((out / "explore_selection.json").read_text())
        pub_ana = json.loads((out / "explore_analysis.json").read_text())
        ok = (comp["exploratory_gate"] == pub_sel["exploratory_gate"] == pub_ana["exploratory_gate"]
              and comp["selected_cell"] == pub_sel["selected_cell"] == pub_ana["selected_cell"])
        detail = ""
        if ok:
            # compare candidates metrics and conditions
            pub_by = {(int(c["cell_width"]), c["family"]): c for c in pub_sel["candidates"]}
            for c in comp["candidates"]:
                p = pub_by.get((c["cell_width"], c["family"]))
                if p is None:
                    ok = False; detail = "candidate missing"; break
                ok, detail = close_obj({
                    "eligible": c["eligible"], "conditions": c["conditions"],
                    "baseline_median_update_lower_bound": c["baseline_median_update_lower_bound"],
                    "baseline_admin_censor_counts": c["baseline_admin_censor_counts"],
                    "a2_first_hit_count": c["a2_first_hit_count"],
                    "a2_final_val_pass_count": c["a2_final_val_pass_count"],
                    "median_ratio_upper_bound": {b: c["paired"][b]["median_upper_bound"] for b in ("A0", "A4")},
                    "certified_cheaper_pairs": {b: c["paired"][b]["certified_cheaper_pairs"] for b in ("A0", "A4")},
                    "worst_median_ratio_upper_bound": c["worst_median_ratio_upper_bound"],
                }, {
                    "eligible": p["eligible"], "conditions": p["conditions"],
                    "baseline_median_update_lower_bound": p["baseline_median_update_lower_bound"],
                    "baseline_admin_censor_counts": p["baseline_admin_censor_counts"],
                    "a2_first_hit_count": p["a2_first_hit_count"],
                    "a2_final_val_pass_count": p["a2_final_val_pass_count"],
                    "median_ratio_upper_bound": p["median_ratio_upper_bound"],
                    "certified_cheaper_pairs": p["certified_cheaper_pairs"],
                    "worst_median_ratio_upper_bound": p["worst_median_ratio_upper_bound"],
                }, 1e-12, f"candidate {c['cell_width']}/{c['family']}")
                if not ok:
                    break
        add("explore_selection_independent_recompute", ok,
            f"gate={comp['exploratory_gate']} selected={comp['selected_cell']} {detail}")
        tokens["explore_selection"] = comp
    else:
        add("explore_selection_independent_recompute", False, "explore records incomplete")

    # 4) Kernel equivalence on new adaptive final checkpoints (independent of pre-run report).
    eq_ok = explore_ok
    eq_max = {"forward": 0.0, "loss": 0.0, "grad_w": 0.0, "grad_c": 0.0}
    eq_count = 0
    if explore_ok:
        data = datasets["explore"]
        raw_tr = data["raw_train"]; raw_va = data["raw_validation"]
        tol = float(config["kernel"]["equivalence_tolerance"])
        for rec in explore_records.values():
            method = rec["method"]
            if method not in ("A1", "A2", "A3"):
                continue
            cw = int(rec["cell_width"]); fam = rec["family"]; seed = int(rec["seed"])
            with np.load(archive / "explore" / rec["final_checkpoint"], allow_pickle=False) as z:
                w, c = z["w"], z["c"]
            x32 = embed(raw_va[:32], cw)
            y32 = data[f"{fam}_validation"][:32]
            invvar = 1.0 / data[f"{fam}_train"].var(axis=0, ddof=0)
            df = float(np.max(np.abs(kernel_forward(x32, w, c, HORIZON, method) -
                                     dense_forward(x32, w, c, HORIZON, method))))
            compute_gc = method != "A3"
            ol, ogw, ogc = dense_loss_grad(x32, y32, w, c, HORIZON, ACTIVE_TIMES,
                                           invvar, method, compute_grad_c=compute_gc)
            nl, ngw, ngc = kernel_loss_grad(x32, y32, w, c, HORIZON, ACTIVE_TIMES,
                                            invvar, method, compute_grad_c=compute_gc)
            dl = abs(nl - ol)
            dgw = float(np.max(np.abs(ngw - ogw)))
            dgc = float(np.max(np.abs(ngc - ogc))) if compute_gc else 0.0
            eq_max["forward"] = max(eq_max["forward"], df)
            eq_max["loss"] = max(eq_max["loss"], dl)
            eq_max["grad_w"] = max(eq_max["grad_w"], dgw)
            eq_max["grad_c"] = max(eq_max["grad_c"], dgc)
            eq_count += 1
            eq_ok = eq_ok and max(df, dl, dgw, dgc) <= tol
    add("kernel_equivalence_on_new_checkpoints", eq_ok and eq_count == 108,
        f"count={eq_count}, max={eq_max}, tol={config['kernel']['equivalence_tolerance']}")

    # 5) Confirmation/major stages conditionally present.
    gate = tokens.get("explore_selection", {}).get("exploratory_gate")
    confirm_dir = archive / "confirm" / "records"
    major_dir = archive / "major" / "records"
    confirm_recs = sorted(confirm_dir.glob("*.json")) if confirm_dir.exists() else []
    major_recs = sorted(major_dir.glob("*.json")) if major_dir.exists() else []
    if gate != "PASS":
        add("confirmation_not_run_after_fail", len(confirm_recs) == 0 and len(major_recs) == 0,
            f"explore gate {gate}; confirm={len(confirm_recs)}, major={len(major_recs)}")
    else:
        selected = tokens["explore_selection"]["selected_cell"]
        tokens["selected"] = selected
        if not confirm_recs:
            add("confirm_absent_allowed_before_launch", True, "exploration PASS; confirm not present")
        else:
            files_before = files["checkpoint_count"]
            c_recs = verify_stage_records("confirm", tokens, config, files, checks, archive,
                                          datasets["confirm"], datasets)
            ok_count = tokens["stage_ok"].get("confirm", 0) == 40
            add("confirm_complete_grid_and_count", ok_count, f"verified {tokens['stage_ok'].get('confirm', 0)}/40")
            if ok_count:
                comp = compute_stage(list(c_recs.values()), config, "confirm", selected)
                pub = json.loads((out / "confirm_analysis.json").read_text())
                ok = (comp["decision"] == pub["decision"]
                      and close_obj({"conditions": comp["conditions"],
                                     "a2_final_test_successes": comp["a2_final_test_successes"],
                                     "paired": comp["paired"]},
                                    {"conditions": pub["conditions"],
                                     "a2_final_test_successes": pub["a2_final_test_successes"],
                                     "paired": pub["paired"]}, 1e-12, "confirm")[0])
                add("confirm_decision_independent_recompute", ok, f"decision={comp['decision']}")
                tokens["confirm_decision"] = comp["decision"]
                if comp["decision"] != "PASS":
                    add("major_not_run_after_confirm_fail", len(major_recs) == 0,
                        f"confirm decision {comp['decision']}; major records={len(major_recs)}")
                elif not major_recs:
                    add("major_absent_allowed_before_launch", True, "confirm PASS; major not present")
                else:
                    m_recs = verify_stage_records("major", tokens, config, files, checks, archive,
                                                  datasets["major"], datasets)
                    ok_m = tokens["stage_ok"].get("major", 0) == 100
                    add("major_complete_grid_and_count", ok_m,
                        f"verified {tokens['stage_ok'].get('major', 0)}/100")
                    if ok_m:
                        compm = compute_stage(list(m_recs.values()), config, "major", selected)
                        pubm = json.loads((out / "major_analysis.json").read_text())
                        okm = (compm["decision"] == pubm["decision"]
                               and close_obj({"conditions": compm["conditions"],
                                              "a2_final_test_successes": compm["a2_final_test_successes"],
                                              "paired": compm["paired"]},
                                             {"conditions": pubm["conditions"],
                                              "a2_final_test_successes": pubm["a2_final_test_successes"],
                                              "paired": pubm["paired"]}, 1e-12, "major")[0])
                        add("major_decision_independent_recompute", okm, f"decision={compm['decision']}")
                        tokens["major_decision"] = compm["decision"]

    # 6) Archive manifest integrity (all external files hashed).
    am_path = out / "archive_manifest.csv"
    am_ok = am_path.exists()
    am_detail = ""
    if am_ok:
        with am_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        listed = set()
        for row in rows:
            rel = row["relative_path"]
            listed.add(rel)
            p = archive / rel
            if not p.exists() or p.stat().st_size != int(row["bytes"]) or raw_hash(p) != row["sha256"]:
                am_ok = False
                am_detail = f"mismatch {rel}"
                break
        if am_ok:
            disk = {str(p.relative_to(archive)).replace("\\", "/")
                    for p in archive.rglob("*") if p.is_file()}
            if disk != listed:
                am_ok = False
                am_detail = f"set mismatch disk={len(disk)} listed={len(listed)}"
    else:
        am_detail = "archive_manifest.csv missing"
    add("new_archive_manifest_integrity", am_ok, f"{len(rows) if am_ok else 0} files; {am_detail}")

    # 7) Learning ledger.
    new_attempts = len(explore_records) + len(confirm_recs) + len(major_recs)
    prior = int(config["prior_learning_runs"])
    total = prior + new_attempts
    add("learning_ledger_within_cap", total <= int(config["global_learning_run_cap"])
        and new_attempts <= int(config["maximum_new_learning_runs"]),
        f"prior {prior} + new {new_attempts} = {total}/{config['global_learning_run_cap']}")

    passed = all(c["pass"] for c in checks)
    result = {
        "study": "ARC-AOS", "version": config["version"], "pass": passed,
        "checks_passed": sum(1 for c in checks if c["pass"]),
        "checks_total": len(checks), "checks": checks,
        "explore_gate": tokens.get("explore_selection", {}).get("exploratory_gate"),
        "selected_cell": tokens.get("explore_selection", {}).get("selected_cell"),
        "confirm_decision": tokens.get("confirm_decision"),
        "major_decision": tokens.get("major_decision"),
        "new_learning_attempts": new_attempts,
        "cumulative_learning_attempts": total,
        "learning_run_cap": int(config["global_learning_run_cap"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    with (out / "verification.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "pass", "detail"])
        writer.writeheader()
        for c in checks:
            writer.writerow(c)
    print(json.dumps({"pass": passed, "checks_passed": result["checks_passed"],
                      "checks_total": result["checks_total"],
                      "explore_gate": result["explore_gate"],
                      "selected_cell": result["selected_cell"],
                      "confirm_decision": result["confirm_decision"],
                      "major_decision": result["major_decision"],
                      "new_learning_attempts": result["new_learning_attempts"]}, indent=2))
    for c in checks:
        if not c["pass"]:
            print("FAIL", c["name"], c["detail"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
