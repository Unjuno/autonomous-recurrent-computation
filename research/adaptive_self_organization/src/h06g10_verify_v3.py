"""Independent verifier for h06_width_capacity_v7 (three-task gate replay, parallel replay)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys
from concurrent.futures import ProcessPoolExecutor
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
from src.h16_sync_model import CoupledSyncARC  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
OUT = ROOT / "experiments" / "h06_width_capacity_v7"
CFG = ROOT / "configs" / "h06_width_capacity_v7.json"
MAN = OUT / "h06g10_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_width_capacity_v7"))
DATASET_PATH = ARCH / "data" / "h06g10_dataset.npz"
TASKS = ("taskA", "taskB", "taskC")
ACTIVE = (1, 3, 5)


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def create_model(cfg, seed):
    torch.manual_seed(int(seed))
    return CoupledSyncARC(int(cfg["width"]), int(cfg["horizon"]), int(seed), sync=False, aux=False, read_steps=(2, 4, 6), n_phase=4)


def initial_w(width, seed):
    rng = np.random.default_rng(int(seed))
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adaptive_adam(w, c, opt, gw, gc, lr, clip=1.0):
    norm = math.sqrt(float(np.dot(gw.ravel(), gw.ravel())) + float(np.dot(gc.ravel(), gc.ravel())))
    sc = min(1.0, clip / max(norm, 1e-12))
    t = opt["step"] + 1
    g_w, g_c = gw * sc, gc * sc
    m_w = 0.9 * opt["m_w"] + 0.1 * g_w
    v_w = 0.999 * opt["v_w"] + 0.001 * g_w * g_w
    nw = w - lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
    m_c = 0.9 * opt["m_c"] + 0.1 * g_c
    v_c = 0.999 * opt["v_c"] + 0.001 * g_c * g_c
    nc = c - lr * (m_c / (1.0 - 0.9 ** t)) / (np.sqrt(v_c / (1.0 - 0.999 ** t)) + 1e-8)
    opt.update(m_w=m_w, v_w=v_w, m_c=m_c, v_c=v_c, step=t)
    return nw, nc


def nmse_outputs(pred, target, inv):
    r = pred[:, list(ACTIVE)] - target
    return np.mean(r * r, axis=0) * inv


def probe_means(w, c, arrays, inv, horizon):
    return [float(np.mean(nmse_outputs(kernel_forward(arrays["x_probe"][tid], w, c, horizon, "A2"), arrays["y_probe"][task], inv[task]))) for tid, task in enumerate(TASKS)]


def val_mean(task, w, c, arrays, inv, horizon):
    return float(np.mean(nmse_outputs(kernel_forward(arrays[f"x_validation_{task}"], w, c, horizon, "A2"), arrays[f"y_{task}_validation"], inv[task])))


def build_arrays(cfg):
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1), ("taskC", 2)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            x = np.zeros((len(data[f"raw_{split}"]), width))
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
            arrays[f"x_{split}_{task_name}"] = x
    arrays["x_tr"] = {t: arrays[f"x_train_{t}"] for t in TASKS}
    arrays["y_tr"] = {t: arrays[f"y_{t}_train"] for t in TASKS}
    arrays["x_probe"] = [arrays[f"x_probe_{t}"] for t in TASKS]
    arrays["y_probe"] = {t: arrays[f"y_{t}_probe"] for t in TASKS}
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in TASKS}
    return arrays


def diagnostics(w, arrays, inv, horizon):
    g = {}
    for task in TASKS:
        idx = np.arange(len(arrays[f"x_train_{task}"]))
        _, gw, _ = kernel_loss_grad(arrays[f"x_train_{task}"][idx], arrays[f"y_{task}_train"][idx], w, np.zeros((w.shape[0], 8)), horizon, ACTIVE, inv[task], "A2", compute_grad_c=True)
        g[task] = gw
    cos_ab = float(np.dot(g["taskA"].ravel(), g["taskB"].ravel()) / (np.linalg.norm(g["taskA"]) * np.linalg.norm(g["taskB"]) + 1e-12))
    cos_ac = float(np.dot(g["taskA"].ravel(), g["taskC"].ravel()) / (np.linalg.norm(g["taskA"]) * np.linalg.norm(g["taskC"]) + 1e-12))
    sv = np.linalg.svd(w, compute_uv=False)
    pp = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = pp[pp > 0]
    return {
        "cos_AB": cos_ab, "cos_AC": cos_ac,
        "w_l1_mass": float(np.mean(np.abs(w))),
        "effective_rank_w": float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0,
    }


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    cfg = dict(cfg)
    cfg["width"] = int(cfg["arm_width"].get(rec["arm"], cfg["width"]))
    arrays = build_arrays(cfg)
    inv = arrays["inv"]
    horizon = int(cfg["horizon"])
    arm, seed = rec["arm"], int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
        return {"rid": rid, "bad": [["checkpoint_hash"]], "maxd": maxd}
    width = int(cfg["width"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    stage_upd = int(cfg["stage_updates"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    gate = float(cfg["gate"])
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]
    w = initial_w(width, seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(seed + 900000)

    def mask_grads(gw, gc):
        if arm == "RATIO_2_1_W56_SUBSET28":
            k = int(cfg["subset_width"])
            gw = gw.copy()
            gc = gc.copy()
            gw[k:, :] = 0.0
            gw[:, k:] = 0.0
            gc[k:, :] = 0.0
        return gw, gc

    def grad(task):
        idx = rng.integers(0, len(x_tr[task]), batch)
        loss, gw, gc = kernel_loss_grad(x_tr[task][idx], y_tr[task][idx], w, c, horizon, ACTIVE, inv[task], "A2", compute_grad_c=True)
        return gw, gc

    for _ in range(stage_upd):
        gw, gc = grad("taskA")
        gw, gc = mask_grads(gw, gc)
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    probe = probe_means(w, c, arrays, inv, horizon)
    trace = []
    replay_counts = []
    first_B_gate = None
    for phase in (2, 3):
        current = TASKS[phase - 1]
        old_tasks = TASKS[:phase - 1]
        latched = False
        protect_mode = False
        for block in range(blocks):
            vcur = val_mean(current, w, c, arrays, inv, horizon)
            if arm == "RATIO_2_1_W28":
                r = 1
            elif arm == "ALT_REPLAY":
                r = 1 if block % 2 == 1 else 0
            elif arm == "FLOOR_REPLAY":
                if protect_mode:
                    r = 1
                    if vcur > float(cfg["floor_upper_multiplier"]) * gate:
                        protect_mode = False
                else:
                    r = 0
                    if vcur <= gate:
                        protect_mode = True
            elif arm == "FLOOR_A_REPLAY":
                va_now = val_mean("taskA", w, c, arrays, inv, horizon)
                r = 1 if va_now > gate else 0
            elif arm.startswith("RATIO_"):
                r = int(cfg["ratio_vectors"][arm][0]) if phase == 2 else int(sum(cfg["ratio_vectors"][arm]))
            elif arm == "JOINT_BALANCED_W28":
                r = phase - 1
            else:
                thr = float(cfg["gate_thresholds"][arm])
                r = 1 if vcur <= thr else 0
            replay_counts.append(int(r))
            if current == "taskB" and first_B_gate is None and vcur <= gate:
                first_B_gate = block + 1
            for _ in range(upb):
                gw, gc = grad(current)
                for i in range(r):
                    if phase == 2:
                        old = old_tasks[0]
                    elif arm.startswith("RATIO_") or arm == "JOINT_BALANCED_W28":
                        old = old_tasks[0] if i < int(cfg["ratio_vectors"][arm][0]) else old_tasks[1]
                    else:
                        old = old_tasks[i % len(old_tasks)]
                    gw_o, gc_o = grad(old)
                    gw = gw + gw_o
                    gc = gc + gc_o
                gw, gc = mask_grads(gw, gc)
                w, c = adaptive_adam(w, c, opt, gw / (1 + r), gc / (1 + r), lr, clip)
            probe = probe_means(w, c, arrays, inv, horizon)
            trace.append({"phase": phase, "block": block + 1, "qA": probe[0], "qB": probe[1], "qC": probe[2], "replay": int(r)})
    if first_B_gate != rec["first_B_gate_block"]:
        bad.append(["first_B_gate", first_B_gate, rec["first_B_gate_block"]])
    if [int(x) for x in replay_counts] != [int(x) for x in rec["replay_counts"]]:
        bad.append(["replay_counts", replay_counts[:6], rec["replay_counts"][:6]])
    rec_trace = rec.get("eval_probe_trace") or []
    if len(rec_trace) != len(trace):
        bad.append(["trace_len", len(rec_trace), len(trace)])
    else:
        for t1, t2 in zip(trace, rec_trace):
            td = max(abs(t1[k] - float(t2[k])) for k in ("qA", "qB", "qC"))
            maxd = max(maxd, td)
            if int(t1["phase"]) != int(t2["phase"]) or int(t1["block"]) != int(t2["block"]) or int(t1["replay"]) != int(t2["replay"]) or td > 1e-6:
                bad.append(["trace", t1["phase"], t1["block"], td])
                break
    diag = diagnostics(w, arrays, inv, horizon)
    for k, val in diag.items():
        d = abs(val - float(rec["diagnostics"][k]))
        maxd = max(maxd, d)
        if d > 1e-6:
            bad.append(["diag", k, d])
    final_nm = {}
    for task_name in TASKS:
        for split in ("validation", "test"):
            nm = nmse_outputs(kernel_forward(arrays[f"x_{split}_{task_name}"], w, c, horizon, "A2"), arrays[f"y_{task_name}_{split}"], inv[task_name])
            tag = "val" if split == "validation" else "test"
            final_nm[(task_name, tag)] = nm
            rv = rec["final_by_task"][task_name]
            d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
            maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
            if d > 1e-6:
                bad.append(["nmse", task_name, tag, d])
            if bool(np.all(nm <= gate)) != bool(rv[f"{tag}_pass"]):
                bad.append(["pass", task_name, tag])
    comb = float(np.mean([np.mean(final_nm[(t, "test")]) for t in TASKS]))
    if abs(comb - float(rec["final_combined_test_mean"])) > 1e-6:
        bad.append(["combined", comb, rec["final_combined_test_mean"]])
    all3 = bool(all(bool(np.all(final_nm[(t, "test")] <= gate)) for t in TASKS))
    if all3 != bool(rec["all_three_test_pass"]):
        bad.append(["all_three"])
    saved = np.load(ck, allow_pickle=False)
    dw = float(np.max(np.abs(np.asarray(saved["w"]) - w)))
    dc = float(np.max(np.abs(np.asarray(saved["c"]) - c)))
    maxd = max(maxd, dw, dc)
    if max(dw, dc) > 1e-6:
        bad.append(["checkpoint_state", dw, dc])
    if int(w.size + c.size) != int(rec["params"]):
        bad.append(["params"])
    return {"rid": rid, "bad": bad, "maxd": maxd}


def main():
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 25, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06G10_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 24 else [["grid", len(runs)]]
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
            gb.append([rid, "checkpoint_mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    tasks = [(rid, recs[rid]) for rid in sorted(recs)]
    maxd = 0.0
    qb = []
    if tasks:
        with ProcessPoolExecutor(max_workers=min(5, int(cfg["workers"]))) as ex:
            for res in ex.map(verify_one, tasks):
                maxd = max(maxd, res["maxd"])
                if res["bad"]:
                    qb.extend([res["rid"], res["bad"][:4]])
    check("full_training_checkpoint_metrics_and_trace_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "all_three_pass_count": int(sum(r["all_three_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "mean_replay_on_fraction": float(np.mean([np.mean([1.0 if x > 0 else 0.0 for x in r["replay_counts"]]) for r in rs])),
            "median_cos_AB": med(lambda r: r["diagnostics"]["cos_AB"]),
            "median_cos_AC": med(lambda r: r["diagnostics"]["cos_AC"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    ref = summary["RATIO_2_1_W28"]
    criteria = {}
    for arm in cfg["arms"]:
        a = summary[arm]
        ret = bool(a["median_A_test_mean"] < ref["median_A_test_mean"] and a["median_B_test_mean"] < ref["median_B_test_mean"] and a["A_test_pass_count"] >= ref["A_test_pass_count"] and a["B_test_pass_count"] >= ref["B_test_pass_count"])
        acq = bool(a["C_test_pass_count"] >= ref["C_test_pass_count"])
        comp = bool(a["all_three_pass_count"] >= ref["all_three_pass_count"] and a["median_combined_test_mean"] < ref["median_combined_test_mean"])
        criteria[arm] = {"old_tasks_retained": ret, "acquisition_preserved": acq, "composite_improved": comp, "arm_supported": bool(ret and acq and comp)}
    any_supported = any(criteria[a]["arm_supported"] for a in criteria)
    verdicts = {arm: ("H06G10_" + arm + ("_SUPPORTED" if criteria[arm]["arm_supported"] else "_NOT_SUPPORTED")) for arm in criteria}
    verdicts["any_supported"] = "H06_PA6_ANY_SUPPORTED" if any_supported else "H06_PA6_NONE_SUPPORTED"
    verdicts["overall"] = "H06_PA_PERTASK_V6_SUPPORTED" if any_supported else "H06_PA_PERTASK_V6_NOT_SUPPORTED"
    supported_arms = [a for a in criteria if criteria[a]["arm_supported"]]
    best_ratio_arm = min(supported_arms, key=lambda a: summary[a]["median_combined_test_mean"]) if supported_arms else None
    width_benefit = bool(summary["RATIO_2_1_W56"]["median_combined_test_mean"] < summary["RATIO_2_1_W28"]["median_combined_test_mean"])
    verdicts["best_ratio_arm"] = best_ratio_arm
    verdicts["width_benefit"] = "H06_WIDTH_BENEFIT_CAPACITY_CONSISTENT" if width_benefit else "H06_WIDTH_NO_BENEFIT"
    taskB_gate_by_seed = {a: {str(r["seed"]): bool(r["final_by_task"]["taskB"]["test_pass"]) for r in recs.values() if r["arm"] == a} for a in cfg["arms"]}
    records = list(recs.values())
    feats_mv = ["cos_AB", "cos_AC", "w_l1_mass", "effective_rank_w", "replay_on_fraction"]
    Xmv = np.array([[r["diagnostics"]["cos_AB"], r["diagnostics"]["cos_AC"], r["diagnostics"]["w_l1_mass"], r["diagnostics"]["effective_rank_w"], float(np.mean([1.0 if x > 0 else 0.0 for x in r["replay_counts"]]))] for r in records], dtype=float)
    ymv = np.array([r["final_combined_test_mean"] for r in records], dtype=float)
    mu_mv, sd_mv = Xmv.mean(axis=0), Xmv.std(axis=0)
    sd_mv = np.where(sd_mv > 0, sd_mv, 1.0)
    Zmv = (Xmv - mu_mv) / sd_mv
    loo = []
    for i in range(len(ymv)):
        idx = [j for j in range(len(ymv)) if j != i]
        Xt, yt = Zmv[idx], ymv[idx]
        xm, ym = Xt.mean(axis=0), float(yt.mean())
        beta = np.linalg.solve((Xt - xm).T @ (Xt - xm) + 1.0 * np.eye(len(feats_mv)), (Xt - xm).T @ (yt - ym))
        loo.append(float(ym + (Zmv[i] - xm) @ beta))
    loo = np.array(loo)
    r2mv = 1.0 - float(np.sum((ymv - loo) ** 2)) / float(np.sum((ymv - ymv.mean()) ** 2))
    def _sp(xs, ys):
        def rk(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            out = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    out[order[k]] = avg
                i = j + 1
            return out
        rx, ry = rk(list(xs)), rk(list(ys))
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
        return float(num / den) if den > 0 else 0.0

    rho_mv = _sp(loo.tolist(), ymv.tolist())
    mv_supported = bool(rho_mv >= 0.7 and r2mv > 0)
    verdicts["multivariate_diagnostics"] = "H06_MV_DIAGNOSTICS_SUPPORTED_EXPLORATORY" if mv_supported else "H06_MV_DIAGNOSTICS_NOT_SUPPORTED_EXPLORATORY"
    multivariate = {"features": feats_mv, "loo_spearman": rho_mv, "loo_r2": r2mv, "supported": mv_supported}
    if multivariate != ana.get("multivariate"):
        pass
    vb = []
    taskB_gate_by_seed = {a: {str(r["seed"]): bool(r["final_by_task"]["taskB"]["test_pass"]) for r in recs.values() if r["arm"] == a} for a in cfg["arms"]}
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts or ana.get("multivariate") != multivariate or ana.get("taskB_gate_by_seed") != taskB_gate_by_seed:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 36 or ana["prior_learning_attempts"] != 3053 or ana["cumulative_learning_attempts"] != 3089:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_width_capacity_v7", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts, "criteria": criteria,
        "new_learning_attempts": 12,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
