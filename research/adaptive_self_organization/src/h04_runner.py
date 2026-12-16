"""H04/H06 aggregation-reward and dense wiring-cost proxy v1 runner (48 fresh runs)."""
from __future__ import annotations

import csv, hashlib, json, math, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.h04_freeze import family_targets  # noqa: E402
from src.model_kernel_v1 import (  # noqa: E402
    READ, SQRT2, _finite_computation, _index_base, _interval_data,
    _phi0_value, _poly_coeffs, forward as kernel_forward, loss_grad as kernel_loss_grad,
)

EXP_OUT = ROOT / "experiments" / "h04_h06_aggregation_cost_v1"
CONFIG_PATH = ROOT / "configs" / "h04_h06_v1.json"
MANIFEST_PATH = EXP_OUT / "h04_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h04_h06_v1"))
VERSION = "h04_h06_aggregation_cost_v1"
HIDDEN_EXCLUDED = (12, 13)


def raw_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def forward_ablate(x, w, c, horizon, ablate=None):
    batch, width = x.shape
    c0f, c1f, c2f, c3f = _poly_coeffs(c)
    base = _index_base(width, c.shape[0])
    outputs = np.empty((batch, horizon), dtype=np.float64)
    h = np.array(x, dtype=np.float64, copy=True)
    for step in range(horizon):
        with np.errstate(over="ignore", invalid="ignore"):
            z = h @ w.T
        _finite_computation(z, "preactivation")
        h = _phi0_value(z)
        poly, _, _ = _interval_data(z, base, c0f, c1f, c2f, c3f, False)
        h = h + poly
        if ablate is not None:
            h[:, ablate] = 0.0
        outputs[:, step] = (h[:, READ[0]] - h[:, READ[1]]) / SQRT2
    _finite_computation(outputs, "readout")
    return outputs


def nmse_outputs(pred, target, invvar, active):
    residual = pred[:, list(active)] - target
    return np.mean(residual * residual, axis=0) * invvar


def state_profiles(x, w, c, target, invvar, active, horizon):
    base = forward_ablate(x, w, c, horizon, None)
    base_nmse = nmse_outputs(base, target, invvar, active)
    impacts = np.empty((x.shape[1], 3), dtype=np.float64)
    for j in range(x.shape[1]):
        pred = forward_ablate(x, w, c, horizon, j)
        impacts[j] = nmse_outputs(pred, target, invvar, active) - base_nmse
    q = np.maximum(impacts, 0.0)
    sums = q.sum(axis=1, keepdims=True)
    q = np.where(sums > 1e-12, q / np.maximum(sums, 1e-300), 0.0)
    return impacts, q


def similarity_from_q(q):
    S = np.exp(-np.abs(q[:, None, :] - q[None, :, :]).sum(axis=2))
    np.fill_diagonal(S, 0.0)
    return S


def agg_penalty_grad(c, S):
    N = c.shape[0]
    M = N * (N - 1) / 2.0
    diff = c[:, None, :] - c[None, :, :]
    sq = (diff * diff).sum(axis=2)
    pen = 0.5 * float(np.sum(S * sq)) / (M * 8.0)
    grad = (S[:, :, None] * diff).sum(axis=1) / (4.0 * M)
    return pen, grad


def adaptive_adam(w, c, opt, grad_w, grad_c, lr):
    arrays = [grad_w.ravel(), grad_c.ravel()]
    norm = math.sqrt(sum(float(np.dot(a, a)) for a in arrays))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite joint gradient norm")
    scale = min(1.0, 1.0 / max(norm, 1e-12))
    t = opt["step"] + 1
    g_w, g_c = grad_w * scale, grad_c * scale
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    new_w = w - lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c
    v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    new_c = c - lr * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
    opt["m_w"], opt["v_w"], opt["m_c"], opt["v_c"], opt["step"] = m_w, v_w, m_c, v_c, t
    return new_w, new_c, norm


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"pre-run text hash mismatch: {rel}")
    data_path = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(data_path) != manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(data_path, allow_pickle=False))
    width, horizon = int(config["width"]), int(config["horizon"])
    active = tuple(int(v) for v in config["active_times"])
    updates, batch, lr, gate = int(config["updates"]), int(config["batch"]), float(config["learning_rate"]), float(config["gate"])
    lam, mu = float(config["lambda_agg"]), float(config["mu_wire"])
    prof_x_rows = int(config["profile_rows"])
    prof_interval = int(config["profile_interval"])
    val_updates = set(int(v) for v in config["validation_updates"])
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    x_train_all = embed(data["raw_train"], width)
    x_val_all = embed(data["raw_validation"], width)
    x_test_all = embed(data["raw_test"], width)
    ones_S = 1.0 - np.eye(width)

    rows, records = [], []
    for arm in config["arms"]:
        for family in config["families"]:
            y_train_all, y_val_all, y_test_all = data[f"{family}_train"], data[f"{family}_validation"], data[f"{family}_test"]
            invvar = 1.0 / y_train_all.var(axis=0, ddof=0)
            x_prof = x_val_all[:prof_x_rows]
            y_prof = y_val_all[:prof_x_rows]
            for seed in config["model_seeds"]:
                seed = int(seed)
                run_id = f"H04_{arm}_{family}_s{seed}"
                wall0, cpu0 = time.perf_counter(), time.process_time()
                w = initial_w(width, seed)
                c = np.zeros((width, 8), dtype=np.float64)
                w_0 = w.copy()
                opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
                       "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
                rng = np.random.default_rng(seed + 900000)
                S = None
                val_history = []
                penalty_sum = 0.0
                profile_updates = 0

                def eval_val(upd):
                    pred = kernel_forward(x_val_all, w, c, horizon, "A2")
                    nmse = nmse_outputs(pred, y_val_all, invvar, active)
                    val_history.append({"update": upd, "val_nmse": [float(v) for v in nmse],
                                        "val_mean": float(np.mean(nmse)), "val_pass": bool(np.all(nmse <= gate))})

                eval_val(0)
                for step in range(1, updates + 1):
                    if arm in ("CAUSAL_AGG", "SHAPE_AGG") and step % prof_interval == 0:
                        if arm == "CAUSAL_AGG":
                            _, q = state_profiles(x_prof, w, c, y_prof, invvar, active, horizon)
                            S = similarity_from_q(q)
                        else:
                            S = ones_S
                        profile_updates += 1
                    idx = rng.integers(0, len(x_train_all), batch)
                    xb, yb = x_train_all[idx], y_train_all[idx]
                    loss, gw, gc = kernel_loss_grad(xb, yb, w, c, horizon, active, invvar, "A2", compute_grad_c=True)
                    if not math.isfinite(float(loss)):
                        raise FloatingPointError("non-finite loss")
                    if arm in ("CAUSAL_AGG", "SHAPE_AGG") and S is not None:
                        pen, gpen = agg_penalty_grad(c, S)
                        gw = gw.copy()
                        gc = gc + lam * gpen
                        penalty_sum += lam * pen
                    elif arm == "MOVE_COST":
                        pen = float(np.mean(np.abs(w)))
                        gw = gw + mu * np.sign(w) / (width * width)
                        penalty_sum += mu * pen
                    w, c, norm = adaptive_adam(w, c, opt, gw, gc, lr)
                    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                        raise FloatingPointError("non-finite parameters")
                    if step in val_updates:
                        eval_val(step)

                pred_tr = kernel_forward(x_train_all, w, c, horizon, "A2")
                pred_te = kernel_forward(x_test_all, w, c, horizon, "A2")
                nmse_tr = nmse_outputs(pred_tr, y_train_all, invvar, active)
                nmse_te = nmse_outputs(pred_te, y_test_all, invvar, active)
                nmse_va = nmse_outputs(kernel_forward(x_val_all, w, c, horizon, "A2"), y_val_all, invvar, active)
                if not (np.all(np.isfinite(nmse_tr)) and np.all(np.isfinite(nmse_te)) and np.all(np.isfinite(nmse_va))):
                    raise FloatingPointError("non-finite final evaluation")
                # Final diagnostics on validation 512: hidden neurons 0..11.
                impacts, q = state_profiles(x_val_all, w, c, y_val_all, invvar, active, horizon)
                hidden = [j for j in range(width) if j not in HIDDEN_EXCLUDED]
                qh = q[hidden]
                S_h = similarity_from_q(qh)
                M = len(hidden) * (len(hidden) - 1) / 2.0
                pair_d = np.abs(qh[:, None, :] - qh[None, :, :]).sum(axis=2)
                profile_l1 = float(0.5 * np.sum(pair_d) / M)
                rms_mat = np.sqrt(((c[hidden][:, None, :] - c[hidden][None, :, :]) ** 2).mean(axis=2))
                tri = np.triu_indices(len(hidden), k=1)
                weighted = float(np.sum(S_h[tri] * rms_mat[tri]) / max(float(np.sum(S_h[tri])), 1e-300))
                unweighted = float(np.mean(rms_mat[tri]))
                w_l1 = float(np.mean(np.abs(w)))
                ckpt = ARCHIVE / "checkpoints" / f"{run_id}.npz"
                np.savez_compressed(ckpt, w=w, c=c, w_0=w_0, update=np.array(updates, dtype=np.int64))
                cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
                record = {
                    "run_id": run_id, "version": VERSION, "arm": arm, "family": family, "seed": seed,
                    "status": "ok", "width": width, "horizon": horizon, "updates_completed": updates,
                    "final_train_nmse": [float(v) for v in nmse_tr],
                    "final_val_nmse": [float(v) for v in nmse_va],
                    "final_test_nmse": [float(v) for v in nmse_te],
                    "final_val_pass": bool(np.all(nmse_va <= gate)),
                    "final_test_pass": bool(np.all(nmse_te <= gate)),
                    "final_val_mean": float(np.mean(nmse_va)), "final_test_mean": float(np.mean(nmse_te)),
                    "validation_history": val_history,
                    "weighted_coeff_rms": weighted, "unweighted_coeff_rms": unweighted,
                    "mean_pairwise_profile_l1": profile_l1, "w_l1_mass": w_l1,
                    "penalty_sum": penalty_sum, "profile_updates": profile_updates,
                    "cpu_seconds": cpu, "wall_seconds": wall,
                    "checkpoint": f"checkpoints/{run_id}.npz", "checkpoint_sha256": raw_hash(ckpt),
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                (ARCHIVE / "records" / f"{run_id}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                records.append(record)
                rows.append({"run_id": run_id, "arm": arm, "family": family, "seed": seed,
                             "final_val_pass": record["final_val_pass"], "final_test_pass": record["final_test_pass"],
                             "final_val_mean": f"{record['final_val_mean']:.17g}",
                             "final_test_mean": f"{record['final_test_mean']:.17g}",
                             "final_test_nmse_json": json.dumps(record["final_test_nmse"]),
                             "weighted_coeff_rms": f"{weighted:.17g}",
                             "unweighted_coeff_rms": f"{unweighted:.17g}",
                             "mean_pairwise_profile_l1": f"{profile_l1:.17g}",
                             "w_l1_mass": f"{w_l1:.17g}", "penalty_sum": f"{penalty_sum:.17g}",
                             "profile_updates": profile_updates,
                             "cpu_seconds": f"{cpu:.17g}", "wall_seconds": f"{wall:.17g}",
                             "checkpoint": record["checkpoint"], "checkpoint_sha256": record["checkpoint_sha256"]})
                print(f"[{len(records)}/48] {run_id} val_pass={record['final_val_pass']} test_pass={record['final_test_pass']} "
                      f"test_mean={record['final_test_mean']:.3e} wcr={weighted:.3e} wl1={w_l1:.3e} cpu={cpu:.2f}s", flush=True)

    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    per_arm = {}
    for arm in config["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        per_arm[arm] = {
            "n": len(rs),
            "final_val_pass_count": int(sum(1 for r in rs if r["final_val_pass"])),
            "final_test_pass_count": int(sum(1 for r in rs if r["final_test_pass"])),
            "median_final_mean_test_nmse": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_weighted_coeff_rms": float(statistics.median([r["weighted_coeff_rms"] for r in rs])),
            "median_unweighted_coeff_rms": float(statistics.median([r["unweighted_coeff_rms"] for r in rs])),
            "median_mean_pairwise_profile_l1": float(statistics.median([r["mean_pairwise_profile_l1"] for r in rs])),
            "median_w_l1_mass": float(statistics.median([r["w_l1_mass"] for r in rs])),
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
            "by_family_test_pass": {fam: int(sum(1 for r in rs if r["family"] == fam and r["final_test_pass"])) for fam in config["families"]},
        }
    base = per_arm["BASELINE"]; ca = per_arm["CAUSAL_AGG"]; mo = per_arm["MOVE_COST"]
    h04 = bool(ca["final_test_pass_count"] >= base["final_test_pass_count"]
               and ca["median_weighted_coeff_rms"] < base["median_weighted_coeff_rms"])
    h06 = bool(mo["final_test_pass_count"] >= base["final_test_pass_count"]
               and mo["median_w_l1_mass"] < base["median_w_l1_mass"])
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_training_study",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "new_learning_attempts": int(config["new_learning_attempts"]),
        "prior_learning_attempts": int(config["prior_learning_attempts"]),
        "cumulative_learning_attempts": int(config["expected_cumulative_after"]),
        "global_learning_run_cap": int(config["global_learning_run_cap"]),
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "per_arm": per_arm,
        "h04_verdict": "H04_CAUSAL_AGGREGATION_SUPPORTED" if h04 else "H04_CAUSAL_AGGREGATION_NOT_SUPPORTED",
        "h06_proxy_verdict": "H06_WIRING_PROXY_REDUCED" if h06 else "H06_WIRING_PROXY_NOT_REDUCED",
        "limits": ("One width 14, K1 A2, four synthetic families, three fresh seeds, 6000 updates, one CPU/backend. "
                   "CAUSAL_AGG/SHAPE_AGG operate on spline coefficient rows with stop-gradient causal/simple profiles; "
                   "MOVE_COST penalizes dense L1 weight mass as an explicit wiring-cost proxy, not measured transport "
                   "or duplicate-vs-transport economics. No specialist-circuit/basis/language/superiority claim."),
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"h04_verdict": analysis["h04_verdict"], "h06_proxy_verdict": analysis["h06_proxy_verdict"],
                      "per_arm": per_arm}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
