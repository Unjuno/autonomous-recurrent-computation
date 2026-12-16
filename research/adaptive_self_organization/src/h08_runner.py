"""H08/H09 hand-specified basis-composite curriculum runner (9 fresh runs)."""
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

from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402

EXP_OUT = ROOT / "experiments" / "h08_h09_basis_composite_v1"
CONFIG_PATH = ROOT / "configs" / "h08_basis_composite_v1.json"
MANIFEST_PATH = EXP_OUT / "h08_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_h09_v1"))
VERSION = "h08_h09_basis_composite_v1"


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def initial_w(width, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
    sc = min(1.0, 1.0 / max(norm, 1e-12)); t = opt["step"] + 1
    g_w, g_c = gw * sc, gc * sc
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w; v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    nw = w - lr * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c; v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    nc = c - lr * (m_c / (1 - 0.9 ** t)) / (np.sqrt(v_c / (1 - 0.999 ** t)) + 1e-8)
    opt.update(m_w=m_w, v_w=v_w, m_c=m_c, v_c=v_c, step=t)
    return nw, nc, norm


def nmse(pred, target, invvar, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    data_path = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(data_path) != manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(data_path, allow_pickle=False))
    width, horizon = int(config["width"]), int(config["horizon"])
    active = tuple(int(v) for v in config["active_times"])
    batch, lr, gate = int(config["batch"]), float(config["learning_rate"]), float(config["gate"])
    ev_int = int(config["eval_interval"])
    x = {split: embed(data[f"raw_{split}"], width) for split in ("train", "validation", "test")}
    ya = {kind: {split: data[f"{kind}_{split}"] for split in ("train", "validation", "test")} for kind in ("basis", "composite")}
    invvar = {kind: 1.0 / ya[kind]["train"].var(axis=0, ddof=0) for kind in ("basis", "composite")}
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    records, rows = [], []

    def train_and_record(run_id, seed, kind, updates, init=None, rng_seed=None, capture_update=None, retention_kind=None):
        wall0, cpu0 = time.perf_counter(), time.process_time()
        if init is None:
            w = initial_w(width, seed); c = np.zeros((width, 8), dtype=np.float64)
        else:
            d = np.load(init, allow_pickle=False)
            w, c = np.asarray(d["w"]).copy(), np.asarray(d["c"]).copy()
        opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w),
               "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
        rng = np.random.default_rng(int(rng_seed if rng_seed is not None else seed + 900000))
        hist = []
        def evaluate(upd, split):
            pred = kernel_forward(x[split], w, c, horizon, "A2")
            nm = nmse(pred, ya[kind][split], invvar[kind], active)
            return [float(v) for v in nm]
        hist.append({"update": 0, "val_nmse": evaluate(0, "validation")})
        captured = None
        snap_w = snap_c = None
        for step in range(1, updates + 1):
            idx = rng.integers(0, len(x["train"]), batch)
            xb, yb = x["train"][idx], ya[kind]["train"][idx]
            loss, gw, gc = kernel_loss_grad(xb, yb, w, c, horizon, active, invvar[kind], "A2", compute_grad_c=True)
            if not math.isfinite(float(loss)):
                raise FloatingPointError("non-finite loss")
            w, c, norm = adaptive_adam(w, c, opt, gw, gc, lr)
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(c))):
                raise FloatingPointError("non-finite params")
            if step % ev_int == 0:
                vm = evaluate(step, "validation")
                hist.append({"update": step, "val_nmse": vm, "val_mean": float(np.mean(vm)), "val_pass": bool(np.all(np.array(vm) <= gate))})
            if step == capture_update:
                v = evaluate(step, "validation"); t = evaluate(step, "test")
                captured = {"update": step, "val_nmse": v, "test_nmse": t,
                            "val_pass": bool(np.all(np.array(v) <= gate)), "test_pass": bool(np.all(np.array(t) <= gate)),
                            "test_mean": float(np.mean(t))}
                snap_w, snap_c = w.copy(), c.copy()
        final_val = evaluate(updates, "validation"); final_test = evaluate(updates, "test")
        ret = None
        if retention_kind is not None:
            rv, rt = evaluate(updates, "validation") if retention_kind == kind else (None, None)
            pred_v = kernel_forward(x["validation"], w, c, horizon, "A2")
            pred_t = kernel_forward(x["test"], w, c, horizon, "A2")
            rv = nmse(pred_v, ya[retention_kind]["validation"], invvar[retention_kind], active)
            rt = nmse(pred_t, ya[retention_kind]["test"], invvar[retention_kind], active)
            ret = {"kind": retention_kind, "val_nmse": [float(v) for v in rv], "test_nmse": [float(v) for v in rt],
                   "val_mean": float(np.mean(rv)), "test_mean": float(np.mean(rt))}
        ckpt = ARCHIVE / "checkpoints" / f"{run_id}.npz"
        payload = {"w": w, "c": c, "update": np.array(updates, dtype=np.int64)}
        if snap_w is not None:
            payload["w_3000"] = snap_w; payload["c_3000"] = snap_c
        np.savez_compressed(ckpt, **payload)
        cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
        rec = {"run_id": run_id, "version": VERSION, "seed": seed, "kind": kind, "status": "ok",
               "updates": updates, "width": width, "horizon": horizon, "gate": gate,
               "final_val_nmse": final_val, "final_test_nmse": final_test,
               "final_val_pass": bool(np.all(np.array(final_val) <= gate)),
               "final_test_pass": bool(np.all(np.array(final_test) <= gate)),
               "final_val_mean": float(np.mean(final_val)), "final_test_mean": float(np.mean(final_test)),
               "history": hist, "captured": captured, "retention": ret,
               "cpu_seconds": cpu, "wall_seconds": wall,
               "checkpoint": f"checkpoints/{run_id}.npz", "checkpoint_sha256": raw_hash(ckpt),
               "generated_utc": datetime.now(timezone.utc).isoformat()}
        (ARCHIVE / "records" / f"{run_id}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        records.append(rec)
        rows.append({"run_id": run_id, "seed": seed, "kind": kind, "updates": updates,
                     "final_val_pass": rec["final_val_pass"], "final_test_pass": rec["final_test_pass"],
                     "final_val_mean": f"{rec['final_val_mean']:.17g}", "final_test_mean": f"{rec['final_test_mean']:.17g}",
                     "captured_test_pass": "" if captured is None else captured["test_pass"],
                     "captured_test_mean": "" if captured is None else f"{captured['test_mean']:.17g}",
                     "retention_test_mean": "" if ret is None else f"{ret['test_mean']:.17g}",
                     "cpu_seconds": f"{cpu:.17g}", "checkpoint": rec["checkpoint"], "checkpoint_sha256": rec["checkpoint_sha256"]})
        print(f"[{len(records)}/9] {run_id} val_pass={rec['final_val_pass']} test_pass={rec['final_test_pass']} "
              f"test_mean={rec['final_test_mean']:.3e} cpu={cpu:.2f}s", flush=True)
        return ckpt

    for seed in config["model_seeds"]:
        seed = int(seed)
        ckptA = train_and_record(f"H08_s{seed}_stageA_basis", seed, "basis", int(config["updates_stage_a"]))
    for seed in config["model_seeds"]:
        seed = int(seed)
        ckptA = ARCHIVE / "checkpoints" / f"H08_s{seed}_stageA_basis.npz"
        train_and_record(f"H08_s{seed}_stageB_pretrain", seed, "composite", int(config["updates_stage_b"]),
                         init=ckptA, rng_seed=seed + 800000, retention_kind="basis")
    for seed in config["model_seeds"]:
        seed = int(seed)
        train_and_record(f"H08_s{seed}_stageB_scratch", seed, "composite", int(config["updates_scratch_total"]),
                         init=None, rng_seed=seed + 800000, capture_update=int(config["updates_stage_b"]))

    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    A = {int(r["seed"]): r for r in records if r["run_id"].endswith("stageA_basis")}
    P = {int(r["seed"]): r for r in records if r["run_id"].endswith("stageB_pretrain")}
    S = {int(r["seed"]): r for r in records if r["run_id"].endswith("stageB_scratch")}
    seeds = sorted(A)
    ratios = [P[s]["final_test_mean"] / max(S[s]["captured"]["test_mean"], 1e-300) for s in seeds]
    p_pass = int(sum(1 for s in seeds if P[s]["final_test_pass"]))
    s_pass = int(sum(1 for s in seeds if S[s]["captured"]["test_pass"]))
    med_ratio = float(statistics.median(ratios))
    n_less = int(sum(1 for r in ratios if r < 1.0))
    supported = bool(p_pass >= s_pass and med_ratio < 1.0 and n_less >= 2)
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_training_study",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "new_learning_attempts": 9, "prior_learning_attempts": 1328,
        "cumulative_learning_attempts": 1337, "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "stage_a_basis": {"final_val_pass_count": int(sum(1 for s in seeds if A[s]["final_val_pass"])),
                          "final_test_pass_count": int(sum(1 for s in seeds if A[s]["final_test_pass"])),
                          "median_test_mean": float(statistics.median([A[s]["final_test_mean"] for s in seeds]))},
        "stage_b_pretrain": {"final_val_pass_count": int(sum(1 for s in seeds if P[s]["final_val_pass"])),
                             "final_test_pass_count": p_pass,
                             "median_test_mean": float(statistics.median([P[s]["final_test_mean"] for s in seeds])),
                             "median_basis_retention_test_mean": float(statistics.median([P[s]["retention"]["test_mean"] for s in seeds])),
                             "median_basis_stageA_test_mean": float(statistics.median([A[s]["final_test_mean"] for s in seeds]))},
        "stage_b_scratch_at_3000": {"final_test_pass_count": s_pass,
                                    "median_test_mean": float(statistics.median([S[s]["captured"]["test_mean"] for s in seeds]))},
        "stage_b_scratch_at_6000": {"final_test_pass_count": int(sum(1 for s in seeds if S[s]["final_test_pass"])),
                                    "median_test_mean": float(statistics.median([S[s]["final_test_mean"] for s in seeds]))},
        "paired_pretrain_over_scratch3000_mean_test_nmse": {"median": med_ratio, "min": float(min(ratios)),
                                                             "max": float(max(ratios)), "count_less_1": n_less,
                                                             "values": ratios},
        "primary_criteria": {"pretrain_pass_ge_scratch3000": bool(p_pass >= s_pass),
                             "median_ratio_lt_1": bool(med_ratio < 1.0), "at_least_2_of_3_ratio_lt_1": bool(n_less >= 2)},
        "h09_verdict": "H09_BASIS_REUSE_SUPPORTED" if supported else "H09_BASIS_REUSE_NOT_SUPPORTED",
        "h08_verdict": "H08_AUTONOMOUS_BASIS_NOT_VERIFIED",
        "limits": ("Hand-specified quadratic basis/composite task, one width 14, K1 A2, three fresh seeds, one CPU/backend. "
                   "No autonomous basis discovery (H08 remains NOT_VERIFIED), no composite circuit measurement, "
                   "no language/Transformer/final-target claim."),
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(analysis, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
