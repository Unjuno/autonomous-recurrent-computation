"""H06/R05/R12 gate-triggered replay v2 on the three-task retention protocol (12 fresh runs)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from src.h16_sync_model import CoupledSyncARC  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward, loss_grad as kernel_loss_grad  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h06_fivetask_v1"
CONFIG_PATH = ROOT / "configs" / "h06_fivetask_v1.json"
MANIFEST_PATH = EXP_OUT / "h06g13_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_fivetask_v1"))
DATASET_PATH = ARCHIVE / "data" / "h06g13_dataset.npz"
VERSION = "h06_fivetask_v1"
TASKS = ("taskA", "taskB", "taskC", "taskD", "taskE", "taskF")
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
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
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


def run_episode(cfg, arrays, arm, init_seed, rng_seed):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    stage_upd = int(cfg["stage_updates"])
    batch, lr, clip = int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["clip"])
    gate = float(cfg["gate"])
    inv = arrays["inv"]
    x_tr, y_tr = arrays["x_tr"], arrays["y_tr"]
    w = initial_w(width, init_seed)
    c = np.zeros((width, 8), dtype=np.float64)
    opt = {"m_w": np.zeros_like(w), "v_w": np.zeros_like(w), "m_c": np.zeros_like(c), "v_c": np.zeros_like(c), "step": 0}
    rng = np.random.default_rng(int(rng_seed))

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
        if not math.isfinite(float(loss)):
            raise FloatingPointError("non-finite loss")
        return gw, gc

    for _ in range(stage_upd):
        gw, gc = grad("taskA")
        gw, gc = mask_grads(gw, gc)
        w, c = adaptive_adam(w, c, opt, gw, gc, lr, clip)
    probe = probe_means(w, c, arrays, inv, horizon)
    trace = []
    replay_counts = []
    first_B_gate = None
    for phase in (2, 3, 4, 5, 6):
        current = TASKS[phase - 1]
        old_tasks = TASKS[:phase - 1]
        latched = False
        protect_mode = False
        for block in range(blocks):
            vcur = val_mean(current, w, c, arrays, inv, horizon)
            if arm == "REPLAY_FIXED_W28":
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
                r = int(cfg["ratio_vectors"][arm][0]) + max(0, phase - 2)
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
                        old = old_tasks[0] if i < int(cfg["ratio_vectors"][arm][0]) else old_tasks[min(i - int(cfg["ratio_vectors"][arm][0]) + 1, len(old_tasks) - 1)]
                    else:
                        old = old_tasks[i % len(old_tasks)]
                    gw_o, gc_o = grad(old)
                    gw = gw + gw_o
                    gc = gc + gc_o
                gw, gc = mask_grads(gw, gc)
                w, c = adaptive_adam(w, c, opt, gw / (1 + r), gc / (1 + r), lr, clip)
            probe = probe_means(w, c, arrays, inv, horizon)
            trace.append({"phase": phase, "block": block + 1, "qA": probe[0], "qB": probe[1], "qC": probe[2], "qD": probe[3], "qE": probe[4], "qF": probe[5], "replay": int(r)})
    return {"w": w, "c": c, "trace": trace, "replay_counts": replay_counts, "probe_final": probe, "first_B_gate": first_B_gate}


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


def run_one(task):
    arm, seed0 = task
    seed = int(seed0)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = dict(cfg)
    cfg["width"] = int(cfg["arm_width"].get(arm, cfg["width"]))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1), ("taskC", 2), ("taskD", 3), ("taskE", 4), ("taskF", 5)):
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
    rid = f"H06G14_{arm}_s{seed}"
    rec_path = ARCHIVE / "records" / f"{rid}.json"
    if rec_path.is_file():
        old_rec = json.loads(rec_path.read_text(encoding="utf-8"))
        old_ck = ARCHIVE / old_rec.get("checkpoint", "")
        if old_rec.get("status") == "ok" and old_ck.is_file() and raw_hash(old_ck) == old_rec.get("checkpoint_sha256"):
            return old_rec
    wall0, cpu0 = time.perf_counter(), time.process_time()
    roll = run_episode(cfg, arrays, arm, seed, seed + 900000)
    w, c = roll["w"], roll["c"]
    horizon = int(cfg["horizon"])
    final_by_task = {}
    for task_name in TASKS:
        for split in ("validation", "test"):
            nm = nmse_outputs(kernel_forward(arrays[f"x_{split}_{task_name}"], w, c, horizon, "A2"), arrays[f"y_{task_name}_{split}"], arrays["inv"][task_name])
            tag = "val" if split == "validation" else "test"
            final_by_task.setdefault(task_name, {})
            final_by_task[task_name][f"{tag}_nmse"] = [float(v) for v in nm]
            final_by_task[task_name][f"{tag}_mean"] = float(np.mean(nm))
            final_by_task[task_name][f"{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
    combined = float(np.mean([final_by_task[t]["test_mean"] for t in TASKS]))
    all3 = bool(all(final_by_task[t]["test_pass"] for t in TASKS))
    diag = diagnostics(w, arrays, arrays["inv"], horizon)
    ck = ARCHIVE / "checkpoints" / f"{rid}.npz"
    np.savez_compressed(ck, w=w, c=c, update=np.array(6000, dtype=np.int64))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    return {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": horizon, "params": int(w.size + c.size),
        "final_by_task": final_by_task, "final_combined_test_mean": combined, "all_tasks_test_pass": all3,
        "task_test_pass_count": int(sum(final_by_task[t]["test_pass"] for t in TASKS)),
        "replay_counts": [int(x) for x in roll["replay_counts"]], "first_B_gate_block": roll["first_B_gate"],
        "eval_probe_trace": roll["trace"],
        "diagnostics": diag,
        "cpu_seconds": cpu, "wall_seconds": wall,
        "checkpoint": f"checkpoints/{ck.name}", "checkpoint_sha256": raw_hash(ck),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in man["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / man["dataset"]["path"]
    if raw_hash(ds) != man["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    tasks = [(arm, int(seed)) for arm in cfg["arms"] for seed in cfg["model_seeds"]]
    results = {}
    with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            results[rec["run_id"]] = rec
            fb = rec["final_by_task"]
            print(f"[{len(results)}/{len(tasks)}] {rec['run_id']} passABCD={''.join('1' if fb[t]['test_pass'] else '0' for t in TASKS)} A={fb['taskA']['test_mean']:.4e} B={fb['taskB']['test_mean']:.4e} C={fb['taskC']['test_mean']:.4e} combined={rec['final_combined_test_mean']:.4e} replay={sum(rec['replay_counts'])}/{len(rec['replay_counts'])} cpu={rec['cpu_seconds']:.2f}s", flush=True)
    records = [results[f"H06G14_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "arm", "seed", "task_test_pass_count", "all_tasks_test_pass", "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "C_val_mean", "C_test_mean", "D_val_mean", "D_test_mean", "E_val_mean", "E_test_mean", "F_val_mean", "F_test_mean", "combined_test_mean", "replay_on_fraction", "cos_AB", "cos_AC", "w_l1_mass", "effective_rank_w", "params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb, dg = r["final_by_task"], r["diagnostics"]
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_test_pass_count": r["task_test_pass_count"], "all_tasks_test_pass": r["all_tasks_test_pass"],
                "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"],
                "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"],
                "C_val_mean": fb["taskC"]["val_mean"], "C_test_mean": fb["taskC"]["test_mean"],
                "D_val_mean": fb["taskD"]["val_mean"], "D_test_mean": fb["taskD"]["test_mean"],
                "E_val_mean": fb["taskE"]["val_mean"], "E_test_mean": fb["taskE"]["test_mean"],
                "F_val_mean": fb["taskF"]["val_mean"], "F_test_mean": fb["taskF"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "replay_on_fraction": float(np.mean([1.0 if x > 0 else 0.0 for x in r["replay_counts"]])),
                "cos_AB": dg["cos_AB"], "cos_AC": dg["cos_AC"], "w_l1_mass": dg["w_l1_mass"], "effective_rank_w": dg["effective_rank_w"],
                "params": r["params"], "cpu_seconds": r["cpu_seconds"],
                "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"],
            })
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "all_tasks_pass_count": int(sum(r["all_tasks_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "D_test_pass_count": int(sum(r["final_by_task"]["taskD"]["test_pass"] for r in rs)),
            "median_D_test_mean": med(lambda r: r["final_by_task"]["taskD"]["test_mean"]),
            "E_test_pass_count": int(sum(r["final_by_task"]["taskE"]["test_pass"] for r in rs)),
            "median_E_test_mean": med(lambda r: r["final_by_task"]["taskE"]["test_mean"]),
            "F_test_pass_count": int(sum(r["final_by_task"]["taskF"]["test_pass"] for r in rs)),
            "median_F_test_mean": med(lambda r: r["final_by_task"]["taskF"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "mean_replay_on_fraction": float(np.mean([np.mean([1.0 if x > 0 else 0.0 for x in r["replay_counts"]]) for r in rs])),
            "median_cos_AB": med(lambda r: r["diagnostics"]["cos_AB"]),
            "median_cos_AC": med(lambda r: r["diagnostics"]["cos_AC"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    ref = summary["REPLAY_FIXED_W28"]
    criteria = {}
    for arm in cfg["arms"]:
        if arm == "REPLAY_FIXED_W28":
            continue
        a = summary[arm]
        ret = bool(all(a[f"{x}_test_pass_count"] >= ref[f"{x}_test_pass_count"] for x in "ABCDE"))
        acq = bool(a["F_test_pass_count"] >= ref["F_test_pass_count"])
        prim = bool(a["all_tasks_pass_count"] >= ref["all_tasks_pass_count"] and a["median_combined_test_mean"] < ref["median_combined_test_mean"])
        criteria[arm] = {"old_tasks_retained": ret, "acquisition_preserved": acq, "primary_improved": prim, "arm_supported": bool(ret and acq and prim)}
    any_supported = any(criteria[a]["arm_supported"] for a in criteria)
    verdicts = {arm: ("H06G14_" + arm + ("_SUPPORTED" if criteria[arm]["arm_supported"] else "_NOT_SUPPORTED")) for arm in criteria}
    verdicts["any_supported"] = "H06_PA14_ANY_SUPPORTED" if any_supported else "H06_PA14_NONE_SUPPORTED"
    verdicts["overall"] = "H06_SIXTASK_V1_SUPPORTED" if any_supported else "H06_SIXTASK_V1_NOT_SUPPORTED"
    bd_gate_by_seed = {a: {str(r["seed"]): {"B": bool(r["final_by_task"]["taskB"]["test_pass"]), "D": bool(r["final_by_task"]["taskD"]["test_pass"]), "E": bool(r["final_by_task"]["taskE"]["test_pass"])} for r in records if r["arm"] == a} for a in cfg["arms"]}
    b_list = [1.0 if r["final_by_task"]["taskB"]["test_pass"] else 0.0 for r in records]
    d_list = [1.0 if r["final_by_task"]["taskD"]["test_pass"] else 0.0 for r in records]
    comb_list = [r["final_combined_test_mean"] for r in records]

    def _corr(xs, ys):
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
        rx, ry = rk(xs), rk(ys)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
        den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
        return float(num / den) if den > 0 else 0.0

    factor_corr = {"taskB_pass_vs_combined": _corr(b_list, comb_list), "taskD_pass_vs_combined": _corr(d_list, comb_list)}
    taskB_gate_by_seed = {a: {str(r["seed"]): bool(r["final_by_task"]["taskB"]["test_pass"]) for r in records if r["arm"] == a} for a in cfg["arms"]}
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
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_gate_triggered_replay_three_task",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 3143,
        "cumulative_learning_attempts": 3161, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts, "bd_gate_by_seed": bd_gate_by_seed, "factor_corr": factor_corr, "multivariate": multivariate, "taskB_gate_by_seed": taskB_gate_by_seed,
        "limits": "Synthetic shared-basis three-task quadratic proxy, plain torch core width14 horizon6 196-param W (kernel metrics with c=0), Phase1 2000 + 2x10 blocksx200 =6000 updates, 4 armsx3 fresh seeds, 9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only; verifier replays evaluation episodes and closed-loop block decisions; stored-data replay assumed free; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
