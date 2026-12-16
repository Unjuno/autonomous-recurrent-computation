"""H10/R11 reflection cubic-harmonic rule consistency + temporal EMA-JEPA runner (12 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h10_arc_jepa_v2_model import ArcJEPA2Net  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h10_reflection_rule_v5"
CONFIG_PATH = ROOT / "configs" / "h10_reflection_rule_v5.json"
MANIFEST_PATH = EXP_OUT / "h10ref_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_reflection_rule_v5"))
VERSION = "h10_reflection_rule_v5"


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def targets_np(raw):
    u, v = raw[:, 0], raw[:, 1]
    return np.column_stack([
        0.25 * (u ** 3 - 3.0 * u * v * v),
        0.25 * (3.0 * u * u * v - v ** 3),
        0.25 * (u * u + v * v),
    ])


def reflect_raw(raw):
    return np.column_stack([raw[:, 0], -raw[:, 1]])


def transform_targets(y):
    return np.column_stack([y[:, 0], -y[:, 1], y[:, 2]])


def cka(a, b):
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    return float(np.linalg.norm(a.T @ b, "fro") ** 2 / max((np.linalg.norm(a.T @ a, "fro") ** 2 * np.linalg.norm(b.T @ b, "fro") ** 2) ** 0.5, 1e-300))


def temporal_jepa_mse(net, raw_t, raw_b):
    with torch.no_grad():
        sa = net.forward_raw(raw_t)[1]
        sb = net.forward_raw(raw_b)[1]
        ta = net.forward_raw(raw_t, use_target=True)[1]
        tb = net.forward_raw(raw_b, use_target=True)[1]
        acc = 0.0
        n = 0
        for states, targets in ((sa, ta), (sb, tb)):
            for t in range(len(states) - 1):
                acc += float(((net.pred(states[t]) - targets[t + 1]) ** 2).mean())
                n += 1
        return acc / max(n, 1)


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in manifest["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / manifest["dataset"]["path"]
    if raw_hash(ds) != manifest["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    xa_tr, xa_va, xa_te = data["raw_train"], data["raw_validation"], data["raw_test"]
    xb_tr, xb_va, xb_te = reflect_raw(xa_tr), reflect_raw(xa_va), reflect_raw(xa_te)
    ya_tr, ya_va, ya_te = targets_np(xa_tr), targets_np(xa_va), targets_np(xa_te)
    yb_tr, yb_va, yb_te = transform_targets(ya_tr), transform_targets(ya_va), transform_targets(ya_te)
    assert np.allclose(yb_tr, targets_np(xb_tr))
    invvar = 1.0 / ya_tr.var(axis=0, ddof=0)
    scale = ya_tr[:, 0] ** 2 + ya_tr[:, 1] ** 2 + 4.0 * ya_tr[:, 2] ** 3
    denom = float(np.mean(scale ** 2))
    upd, batch, lr, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    lam, tau, leq, pred_h = float(cfg["lambda_jepa"]), float(cfg["ema_tau"]), float(cfg["lambda_equiv"]), int(cfg["pred_hidden"])
    t_sign = torch.tensor([1.0, -1.0, 1.0])
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["arms"]) * len(cfg["model_seeds"])
    for arm in cfg["arms"]:
        for seed in cfg["model_seeds"]:
            seed = int(seed)
            rid = f"H10REF_{arm}_s{seed}"
            wall0, cpu0 = time.perf_counter(), time.process_time()
            torch.manual_seed(seed)
            net = ArcJEPA2Net(width, pred_h, horizon, tau)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            rng = np.random.default_rng(seed + 900000)
            hist = []

            def metric(raw_np, tgt):
                with torch.no_grad():
                    out, _ = net.forward_raw(torch.tensor(raw_np, dtype=torch.float32))
                return [float(v) for v in np.mean((out.numpy().astype(np.float64) - tgt) ** 2, axis=0) * invvar]

            def eval_all():
                return metric(xa_va, ya_va) + metric(xb_va, yb_va)

            hist.append({"update": 0, "val_nmse": eval_all()})
            for step in range(1, upd + 1):
                idx = rng.integers(0, len(xa_tr), batch)
                raw_a = torch.tensor(xa_tr[idx], dtype=torch.float32)
                raw_b = torch.tensor(xb_tr[idx], dtype=torch.float32)
                ya = torch.tensor(ya_tr[idx], dtype=torch.float32)
                yb = torch.tensor(yb_tr[idx], dtype=torch.float32)
                opt.zero_grad()
                oa, sa = net.forward_raw(raw_a)
                ob, sb = net.forward_raw(raw_b)
                loss = (((oa - ya) ** 2) + ((ob - yb) ** 2)).mean()
                if arm in ("TEMPORAL_EMA", "RULE_TEMPORAL"):
                    with torch.no_grad():
                        _, ta = net.forward_raw(raw_a, use_target=True)
                        _, tb = net.forward_raw(raw_b, use_target=True)
                    jpm = 0.0
                    n = 0
                    for states, targets in ((sa, ta), (sb, tb)):
                        for t in range(len(states) - 1):
                            jpm = jpm + ((net.pred(states[t]) - targets[t + 1]) ** 2).mean()
                            n += 1
                    loss = loss + lam * jpm / max(n, 1)
                if arm in ("RULE_EQUIV", "RULE_TEMPORAL"):
                    loss = loss + leq * ((ob - oa * t_sign) ** 2).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float(cfg["clip"]))
                opt.step()
                net.update_target()
                if step % ev == 0:
                    vm = eval_all()
                    hist.append({"update": step, "val_nmse": vm, "val_pass": bool(np.all(np.array(vm) <= gate))})
            final_val = eval_all()
            final_test = metric(xa_te, ya_te) + metric(xb_te, yb_te)
            with torch.no_grad():
                oa, sa = net.forward_raw(torch.tensor(xa_te, dtype=torch.float32))
                ob, sb = net.forward_raw(torch.tensor(xb_te, dtype=torch.float32))
                oa = oa.numpy().astype(np.float64)
                ob = ob.numpy().astype(np.float64)
                hA = sa[-1].numpy().astype(np.float64)
                hB = sb[-1].numpy().astype(np.float64)
            ck = cka(hA, hB)
            jpm = temporal_jepa_mse(net, torch.tensor(xa_te, dtype=torch.float32), torch.tensor(xb_te, dtype=torch.float32))
            refl_expected = oa * np.array([1.0, -1.0, 1.0])
            refl_err = float(np.mean(np.mean((ob - refl_expected) ** 2, axis=0) * invvar))
            rA = oa[:, 0] ** 2 + oa[:, 1] ** 2 - 4.0 * oa[:, 2] ** 3
            rB = ob[:, 0] ** 2 + ob[:, 1] ** 2 - 4.0 * ob[:, 2] ** 3
            alg_err = float(np.mean((rA * rA + rB * rB) / 2.0) / denom)
            ckpt = ARCHIVE / "checkpoints" / f"{rid}.pt"
            torch.save(net.state_dict(), ckpt)
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            params_W = int(net.W.numel())
            params_pred = int(sum(p.numel() for p in net.pred.parameters()))
            rec = {
                "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
                "updates": upd, "params_W": params_W, "params_pred": params_pred,
                "params_total": params_W + params_pred, "ema_tau": tau,
                "lambda_jepa": lam, "lambda_equiv": leq,
                "final_val_nmse": final_val, "final_test_nmse": final_test,
                "final_val_pass": bool(np.all(np.array(final_val) <= gate)),
                "final_test_pass": bool(np.all(np.array(final_test) <= gate)),
                "final_val_mean": float(np.mean(final_val)), "final_test_mean": float(np.mean(final_test)),
                "latent_cka": ck, "reflection_equivariance_error": refl_err,
                "algebraic_identity_error": alg_err, "temporal_jepa_prediction_mse": jpm,
                "history": hist, "cpu_seconds": cpu, "wall_seconds": wall,
                "checkpoint": f"checkpoints/{rid}.pt", "checkpoint_sha256": raw_hash(ckpt),
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} val_pass={rec['final_val_pass']} test_pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} cka={ck:.3f} refl={refl_err:.3e} alg={alg_err:.3e} cpu={cpu:.2f}s", flush=True)
    fields = ["run_id", "arm", "seed", "final_val_pass", "final_test_pass", "final_val_mean", "final_test_mean", "latent_cka", "reflection_equivariance_error", "algebraic_identity_error", "temporal_jepa_prediction_mse", "params_W", "params_pred", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({k: (f"{r[k]:.17g}" if isinstance(r[k], float) else r[k]) for k in fields})
    summ = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        summ[arm] = {
            "n": len(rs), "final_val_pass_count": int(sum(r["final_val_pass"] for r in rs)),
            "final_test_pass_count": int(sum(r["final_test_pass"] for r in rs)),
            "median_final_test_mean": float(statistics.median([r["final_test_mean"] for r in rs])),
            "median_latent_cka": float(statistics.median([r["latent_cka"] for r in rs])),
            "median_reflection_equivariance_error": float(statistics.median([r["reflection_equivariance_error"] for r in rs])),
            "median_algebraic_identity_error": float(statistics.median([r["algebraic_identity_error"] for r in rs])),
            "median_temporal_jepa_prediction_mse": float(statistics.median([r["temporal_jepa_prediction_mse"] for r in rs])),
            "params_W": rs[0]["params_W"], "params_pred": rs[0]["params_pred"],
            "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
    s = summ["SUPERVISED"]

    def arm_criteria(name):
        a = summ[name]
        q = bool(a["final_test_pass_count"] >= s["final_test_pass_count"] and a["median_final_test_mean"] <= s["median_final_test_mean"])
        refl = bool(a["median_reflection_equivariance_error"] < s["median_reflection_equivariance_error"])
        alg = bool(a["median_algebraic_identity_error"] < s["median_algebraic_identity_error"])
        return {"quality_preserved": q, "reflection_equivariance_improved": refl, "algebraic_identity_improved": alg, "all": bool(q and refl and alg)}

    crit_refl = arm_criteria("RULE_EQUIV")
    crit_comb = arm_criteria("RULE_TEMPORAL")
    primary = "H10_REFLECTION_RULE_CONSISTENCY_SUPPORTED" if crit_refl["all"] else "H10_REFLECTION_RULE_CONSISTENCY_NOT_SUPPORTED"
    secondary = "H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_SUPPORTED" if crit_comb["all"] else "H10_REFLECTION_TEMPORAL_RULE_CONSISTENCY_NOT_SUPPORTED"
    verdicts = {
        "quality_preserved": "H10_REFLECTION_RULE_QUALITY_PRESERVED" if crit_refl["quality_preserved"] else "H10_REFLECTION_RULE_QUALITY_NOT_PRESERVED",
        "reflection_equivariance_improved": "H10_REFLECTION_EQUIVARIANCE_IMPROVED" if crit_refl["reflection_equivariance_improved"] else "H10_REFLECTION_EQUIVARIANCE_NOT_IMPROVED",
        "algebraic_identity_improved": "H10_REFLECTION_ALGEBRAIC_IDENTITY_IMPROVED" if crit_refl["algebraic_identity_improved"] else "H10_REFLECTION_ALGEBRAIC_IDENTITY_NOT_IMPROVED",
        "primary": primary,
        "exploratory_combined": secondary,
    }
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_reflection_rule_consistency_temporal_jepa_intervention",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 12, "prior_learning_attempts": 1988,
        "cumulative_learning_attempts": 2000, "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "arms": summ,
        "criteria": {"primary_RULE_EQUIV_vs_SUPERVISED": crit_refl, "exploratory_RULE_TEMPORAL_vs_SUPERVISED": crit_comb},
        "verdicts": verdicts,
        "limits": "Tiny fixed-phi cubic/radial reflection proxy, width14, one lambda_equiv0.5 and lambda_jepa0.1, 4 arms×3 fresh seeds, CPU only; output reflection/cubic identity proxies, latent CKA and temporal state-prediction MSE only; no language/KV-cache/circuit-sharing/theorem or broad H10/R11/final-target claim.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdicts": verdicts, "criteria": analysis["criteria"], "arms": summ}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
