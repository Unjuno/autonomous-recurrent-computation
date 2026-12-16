"""Independent verifier for h10_reflection_rule_v5."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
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
OUT = ROOT / "experiments" / "h10_reflection_rule_v5"
CFG = ROOT / "configs" / "h10_reflection_rule_v5.json"
MAN = OUT / "h10ref_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h10_reflection_rule_v5"))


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
    return np.column_stack([0.25 * (u ** 3 - 3.0 * u * v * v), 0.25 * (3.0 * u * u * v - v ** 3), 0.25 * (u * u + v * v)])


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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 25, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False))
    xa_va, xa_te = data["raw_validation"], data["raw_test"]
    xb_va, xb_te = reflect_raw(xa_va), reflect_raw(xa_te)
    ya_va, ya_te = targets_np(xa_va), targets_np(xa_te)
    yb_va, yb_te = transform_targets(ya_va), transform_targets(ya_te)
    ya_tr = targets_np(data["raw_train"])
    invvar = 1.0 / ya_tr.var(axis=0, ddof=0)
    denom = float(np.mean((ya_tr[:, 0] ** 2 + ya_tr[:, 1] ** 2 + 4.0 * ya_tr[:, 2] ** 3) ** 2))
    expected = {f"H10REF_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 12 else [["grid", len(runs)]]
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
        net = ArcJEPA2Net(int(cfg["width"]), int(cfg["pred_hidden"]), int(cfg["horizon"]), float(cfg["ema_tau"]))
        net.load_state_dict(torch.load(ck, map_location="cpu"))
        net.eval()

        def metric(raw_np, tgt):
            with torch.no_grad():
                out, _ = net.forward_raw(torch.tensor(raw_np, dtype=torch.float32))
            return [float(v) for v in np.mean((out.numpy().astype(np.float64) - tgt) ** 2, axis=0) * invvar]

        fv = metric(xa_va, ya_va) + metric(xb_va, yb_va)
        ft = metric(xa_te, ya_te) + metric(xb_te, yb_te)
        diffs = [float(np.max(np.abs(np.array(fv) - np.array(rec["final_val_nmse"])))), float(np.max(np.abs(np.array(ft) - np.array(rec["final_test_nmse"]))))]
        maxd = max(maxd, max(diffs))
        if max(diffs) > 1e-6 or bool(np.all(np.array(fv) <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(np.array(ft) <= gate)) != bool(rec["final_test_pass"]):
            qb.append([rid, "quality", diffs])
        with torch.no_grad():
            oa, sa = net.forward_raw(torch.tensor(xa_te, dtype=torch.float32))
            ob, sb = net.forward_raw(torch.tensor(xb_te, dtype=torch.float32))
            oa = oa.numpy().astype(np.float64)
            ob = ob.numpy().astype(np.float64)
            hA = sa[-1].numpy().astype(np.float64)
            hB = sb[-1].numpy().astype(np.float64)
        ck_val = cka(hA, hB)
        jpm = temporal_jepa_mse(net, torch.tensor(xa_te, dtype=torch.float32), torch.tensor(xb_te, dtype=torch.float32))
        refl_expected = oa * np.array([1.0, -1.0, 1.0])
        refl_err = float(np.mean(np.mean((ob - refl_expected) ** 2, axis=0) * invvar))
        rA = oa[:, 0] ** 2 + oa[:, 1] ** 2 - 4.0 * oa[:, 2] ** 3
        rB = ob[:, 0] ** 2 + ob[:, 1] ** 2 - 4.0 * ob[:, 2] ** 3
        alg_err = float(np.mean((rA * rA + rB * rB) / 2.0) / denom)
        md = max(abs(ck_val - rec["latent_cka"]), abs(refl_err - rec["reflection_equivariance_error"]), abs(alg_err - rec["algebraic_identity_error"]), abs(jpm - rec["temporal_jepa_prediction_mse"]))
        maxd = max(maxd, md)
        if md > 1e-6:
            qb.append([rid, "metrics", md])
        if int(rec["params_W"]) != int(net.W.numel()) or int(rec["params_pred"]) != int(sum(p.numel() for p in net.pred.parameters())):
            qb.append([rid, "params"])
    check("checkpoint_quality_rule_and_cka_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summ = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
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
        "primary": primary, "exploratory_combined": secondary,
    }
    vb = []
    if ana["arms"] != summ or ana["verdicts"] != verdicts:
        vb.append("summary_or_verdicts")
    if ana["criteria"] != {"primary_RULE_EQUIV_vs_SUPERVISED": crit_refl, "exploratory_RULE_TEMPORAL_vs_SUPERVISED": crit_comb}:
        vb.append("criteria")
    if ana["new_learning_attempts"] != 12 or ana["prior_learning_attempts"] != 1988 or ana["cumulative_learning_attempts"] != 2000 or ana["global_learning_run_cap"] != 2000:
        vb.append("ledger")
    check("analysis_verdict_and_ledger_recomputed", len(vb) == 0, f"primary={primary} combined={secondary} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h10_reflection_rule_v5", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "new_learning_attempts": 12,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
