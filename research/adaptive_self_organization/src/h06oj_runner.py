"""H06/R05/R12 joint long-budget and gate-aware stopping v1 runner (12 fresh runs)."""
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
from src.h16_sync_model import CoupledSyncARC, N_HIDDEN  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h06_order_cond_intervention_v2"
CONFIG_PATH = ROOT / "configs" / "h06_order_cond_intervention_v2.json"
MANIFEST_PATH = EXP_OUT / "h06oj_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_order_cond_intervention_v2"))
DATASET_PATH = ARCHIVE / "data" / "h06oj_dataset.npz"
VERSION = "h06_order_cond_intervention_v2"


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
    return CoupledSyncARC(
        int(cfg["width"]), int(cfg["horizon"]), int(seed),
        sync=False, aux=False, read_steps=tuple(int(v) for v in cfg["read_steps"]), n_phase=4,
    )


def nmse_out(pred, target, inv):
    return np.mean((pred - target) ** 2, axis=0) * inv


def forward_np(model, x_np):
    with torch.no_grad():
        pred, _ = model(torch.tensor(x_np, dtype=torch.float32))
    return pred.numpy().astype(np.float64)


def forward_intervene(model, x_np, neuron_ablate=None, temporal_boundary=None):
    from src.h10_arc_jepa_v2_model import phi as _phi
    x = torch.tensor(x_np, dtype=torch.float32)
    h = x
    outs = []
    with torch.no_grad():
        for step in range(1, model.horizon + 1):
            h = _phi(h @ model.W.T)
            if neuron_ablate is not None:
                h[:, neuron_ablate] = 0.0
            if temporal_boundary is not None and step == temporal_boundary:
                h[:, :N_HIDDEN] = 0.0
            if step in model.read_steps:
                outs.append((h[:, 12] - h[:, 13]) / math.sqrt(2.0))
    return torch.stack(outs, dim=1).numpy().astype(np.float64)


def entropy_eff(pos):
    s = float(pos.sum())
    if s <= 0:
        return 0.0, 0.0
    q = pos / s
    nz = q[q > 0]
    return float(np.exp(-np.sum(nz * np.log(nz)))), float(q.max())


def diagnostics(model, arrays, inv):
    profs, tops, effs, paths = [], [], [], []
    for task in ("taskA", "taskB"):
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = nmse_out(forward_intervene(model, x_val), y_val, inv[task])
        I = np.empty((N_HIDDEN, 3))
        for j in range(N_HIDDEN):
            I[j] = nmse_out(forward_intervene(model, x_val, neuron_ablate=j), y_val, inv[task]) - base
        pos = np.maximum(I.mean(axis=1), 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(N_HIDDEN)
        eff, _ = entropy_eff(pos)
        profs.append(prof)
        tops.append(set(int(j) for j in np.argsort(-prof)[:4]))
        effs.append(float(eff))
        T = np.empty(5)
        for b in range(1, 6):
            T[b - 1] = float(np.mean(nmse_out(forward_intervene(model, x_val, temporal_boundary=b), y_val, inv[task]) - base))
        eff_paths, _ = entropy_eff(np.maximum(T, 0.0))
        paths.append(float(eff_paths))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    g = {}
    for task in ("taskA", "taskB"):
        model.zero_grad(set_to_none=True)
        pred, _ = model(torch.tensor(arrays[f"x_train_{task}"], dtype=torch.float32))
        loss = (((pred - torch.tensor(arrays[f"y_{task}_train"], dtype=torch.float32)) ** 2) * torch.tensor(inv[task], dtype=torch.float32)).mean()
        loss.backward()
        g[task] = model.W.grad.detach().numpy().astype(np.float64).copy()
    model.zero_grad(set_to_none=True)
    cos_ab = float(np.dot(g["taskA"].ravel(), g["taskB"].ravel()) / (np.linalg.norm(g["taskA"]) * np.linalg.norm(g["taskB"])))
    ua = np.linalg.svd(g["taskA"], full_matrices=False)[0][:, :4]
    ub = np.linalg.svd(g["taskB"], full_matrices=False)[0][:, :4]
    sv = np.linalg.svd(ua.T @ ub, compute_uv=False)
    min_angle = float(math.degrees(math.acos(max(min(float(sv.min()), 1.0), -1.0))))
    proj_b = float(np.linalg.norm(ua.T @ g["taskB"]) / np.linalg.norm(g["taskB"]))
    w = model.W.detach().numpy().astype(np.float64)
    p = np.linalg.svd(w, compute_uv=False)
    pp = p * p / max(float(np.sum(p * p)), 1e-300)
    nz = pp[pp > 0]
    return {
        "cos_AB": cos_ab, "min_principal_angle_deg": min_angle, "proj_B_on_UA4": proj_b,
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1],
        "effective_temporal_paths_A": paths[0], "effective_temporal_paths_B": paths[1],
        "w_l1_mass": float(np.mean(np.abs(w))),
        "effective_rank_w": float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0,
    }


def run_one(task):
    arm, seed0 = task
    seed = int(seed0)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            arrays[f"x_{split}_{task_name}"] = np.column_stack([
                np.zeros((len(data[f"raw_{split}"]), width)),
            ]).astype(np.float64)
            x = arrays[f"x_{split}_{task_name}"]
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
    inv = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB")}
    rid = f"H06OJ_{arm}_s{seed}"
    rec_path = ARCHIVE / "records" / f"{rid}.json"
    if rec_path.is_file():
        old_rec = json.loads(rec_path.read_text(encoding="utf-8"))
        old_ck = ARCHIVE / old_rec.get("checkpoint", "")
        if old_rec.get("status") == "ok" and old_ck.is_file() and raw_hash(old_ck) == old_rec.get("checkpoint_sha256"):
            return old_rec
    wall0, cpu0 = time.perf_counter(), time.process_time()
    model = create_model(cfg, seed)
    _order = int(arm.split("ORD")[1].split("_")[0]) if "ORD" in arm else 1
    _grad_rng = np.random.default_rng(seed + 700000 + (_order - 1) * 7919)
    _bs = int(cfg["batch"])
    _gs = {}
    for _task in ("taskA", "taskB"):
        _idx = _grad_rng.integers(0, len(arrays["x_train_" + _task]), _bs)
        model.zero_grad(set_to_none=True)
        _pred, _ = model(torch.tensor(arrays["x_train_" + _task][_idx], dtype=torch.float32))
        _tgt = torch.tensor(arrays["y_" + _task + "_train"][_idx], dtype=torch.float32)
        _iv = torch.tensor(inv[_task], dtype=torch.float32)
        _loss = (((_pred - _tgt) ** 2) * _iv).mean()
        _loss.backward()
        _gs[_task] = model.W.grad.detach().numpy().astype(np.float64).copy()
    model.zero_grad(set_to_none=True)
    _u = np.linalg.svd(_gs["taskA"] + _gs["taskB"], full_matrices=False)[0][:, :4]
    _w0 = model.W.detach().numpy().astype(np.float64)
    align_proj = float(np.linalg.norm(_u.T @ _w0))
    if arm.endswith("A050") or arm.endswith("A100"):
        _alpha = 0.5 if arm.endswith("A050") else 1.0
        _wn = _w0 + _alpha * (_u @ (_u.T @ _w0))
        _qn, _rn = np.linalg.qr(_wn)
        _wn = _qn * np.where(np.diag(_rn) >= 0, 1.0, -1.0)
        with torch.no_grad():
            model.W.copy_(torch.tensor(_wn, dtype=torch.float32))
    w0 = model.W.detach().numpy().astype(np.float64)
    sv0 = np.linalg.svd(w0, compute_uv=False)
    eig0 = np.linalg.eigvals(w0)
    spectrum = {
        "fro_norm": float(np.linalg.norm(w0)),
        "spectral_norm": float(sv0.max()),
        "condition_number": float(sv0.max() / max(sv0.min(), 1e-12)),
        "stable_rank": float(np.sum(sv0 * sv0) / max(sv0.max() ** 2, 1e-300)),
        "max_abs_eigenvalue": float(np.max(np.abs(eig0))),
    }
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["arm_learning_rates"].get(arm, cfg["learning_rate"])))
    rng = np.random.default_rng(seed + 900000 + (_order - 1) * 7919)
    batch, clip = int(cfg["batch"]), float(cfg["clip"])
    inv_t = {t: torch.tensor(inv[t], dtype=torch.float32) for t in ("taskA", "taskB")}
    xtrA = torch.tensor(arrays["x_train_taskA"], dtype=torch.float32)
    ytrA = torch.tensor(arrays["y_taskA_train"], dtype=torch.float32)
    xtrB = torch.tensor(arrays["x_train_taskB"], dtype=torch.float32)
    ytrB = torch.tensor(arrays["y_taskB_train"], dtype=torch.float32)
    gate_interval = int(cfg["gate_check_interval"])
    n_upd = int(cfg["arm_updates"].get(arm, 10000))
    first_both = None
    updates_run = 0
    losses = []
    fingerprint = []
    trajectory = []
    sA = sB = float(cfg["loss_norm_init"])
    ema = float(cfg["loss_norm_ema"])
    for step in range(1, n_upd + 1):
        idxA = rng.integers(0, len(xtrA), batch)
        idxB = rng.integers(0, len(xtrB), batch)
        xbA, ybA = xtrA[torch.from_numpy(idxA)], ytrA[torch.from_numpy(idxA)]
        xbB, ybB = xtrB[torch.from_numpy(idxB)], ytrB[torch.from_numpy(idxB)]
        opt.zero_grad()
        predA, _ = model(xbA)
        lossA = (((predA - ybA) ** 2) * inv_t["taskA"]).mean()
        predB, _ = model(xbB)
        lossB = (((predB - ybB) ** 2) * inv_t["taskB"]).mean()
        if arm == "JOINT_10K_LOSS_NORM":
            loss = 0.5 * lossA / sA + 0.5 * lossB / sB
            sA = ema * sA + (1.0 - ema) * float(lossA.item())
            sB = ema * sB + (1.0 - ema) * float(lossB.item())
        else:
            loss = 0.5 * lossA + 0.5 * lossB
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        updates_run = step
        if step % gate_interval == 0:
            va = nmse_out(forward_np(model, arrays["x_validation_taskA"]), arrays["y_taskA_validation"], inv["taskA"])
            vb = nmse_out(forward_np(model, arrays["x_validation_taskB"]), arrays["y_taskB_validation"], inv["taskB"])
            both = bool(np.all(va <= float(cfg["gate"])) and np.all(vb <= float(cfg["gate"])))
            if both and first_both is None:
                first_both = step
                if arm == "JOINT_GATE_STOP":
                    break
        if step % 100 == 0:
            w_np = model.W.detach().numpy().astype(np.float64)
            sv_t = np.linalg.svd(w_np, compute_uv=False)
            oA = forward_np(model, arrays["x_probe_taskA"])
            fingerprint.append({"step": step, "loss": float(loss.item()), "fro_norm": float(np.linalg.norm(w_np)), "sv1": float(sv_t[0]), "sv4": float(sv_t[3]), "trace": float(np.trace(w_np)), "outA_norm": float(np.linalg.norm(oA)), "outA_mean": float(np.mean(oA))})
        if step % 500 == 0:
            predA2, _ = model(xbA)
            lA2 = (((predA2 - ybA) ** 2) * inv_t["taskA"]).mean()
            predB2, _ = model(xbB)
            lB2 = (((predB2 - ybB) ** 2) * inv_t["taskB"]).mean()
            gA2 = torch.autograd.grad(lA2, model.W, create_graph=True)[0]
            gB2 = torch.autograd.grad(lB2, model.W, create_graph=True)[0]
            cos_t = float((gA2 * gB2).sum().item() / (float(gA2.norm()) * float(gB2.norm()) + 1e-12))
            ua_t = torch.linalg.svd(gA2.detach(), full_matrices=False)[0][:, :4]
            ub_t = torch.linalg.svd(gB2.detach(), full_matrices=False)[0][:, :4]
            sv_t = torch.linalg.svdvals(ua_t.T @ ub_t)
            angles_t = [float(math.degrees(math.acos(max(min(float(x), 1.0), -1.0)))) for x in sv_t]
            proj_t = float(torch.linalg.norm(ua_t.T @ gB2.detach()) / (torch.linalg.norm(gB2.detach()) + 1e-12))
            g_t = (gA2 + gB2) / 2.0
            vec = torch.ones_like(g_t) / math.sqrt(float(g_t.numel()))
            lam_t = 0.0
            for _ in range(2):
                hv = torch.autograd.grad((g_t * vec).sum(), model.W, retain_graph=True)[0]
                lam_t = float((hv * vec).sum().item())
                vec = (hv / (hv.norm() + 1e-12)).detach()
            vA_t = nmse_out(forward_np(model, arrays["x_validation_taskA"]), arrays["y_taskA_validation"], inv["taskA"])
            vB_t = nmse_out(forward_np(model, arrays["x_validation_taskB"]), arrays["y_taskB_validation"], inv["taskB"])
            trajectory.append({"step": step, "cos_AB": cos_t, "val_A": float(np.mean(vA_t)), "val_B": float(np.mean(vB_t)), "principal_angles_deg": angles_t, "proj_B_on_UA4": proj_t, "sharpness": lam_t})
    first_losses = np.array(losses[:1000])
    loss_var_1000 = float(first_losses.var())
    _mu, _sd = float(first_losses.mean()), float(first_losses.std())
    loss_spike_count_1000 = int(np.sum(first_losses > _mu + 3.0 * _sd))
    final_by_task = {}
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            nm = nmse_out(forward_np(model, arrays[f"x_{split}_{task_name}"]), arrays[f"y_{task_name}_{split}"], inv[task_name])
            tag = "val" if split == "validation" else "test"
            final_by_task.setdefault(task_name, {})
            final_by_task[task_name][f"{tag}_nmse"] = [float(v) for v in nm]
            final_by_task[task_name][f"{tag}_mean"] = float(np.mean(nm))
            final_by_task[task_name][f"{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
    combined = 0.5 * (final_by_task["taskA"]["test_mean"] + final_by_task["taskB"]["test_mean"])
    both_pass = bool(final_by_task["taskA"]["test_pass"] and final_by_task["taskB"]["test_pass"])
    both_val_pass = bool(final_by_task["taskA"]["val_pass"] and final_by_task["taskB"]["val_pass"])
    eps_gate = {}
    for eps in (0.02, 0.05):
        eps_gate[str(eps)] = {
            "val_A": bool(np.all(np.array(final_by_task["taskA"]["val_nmse"]) <= eps)),
            "val_B": bool(np.all(np.array(final_by_task["taskB"]["val_nmse"]) <= eps)),
            "test_A": bool(np.all(np.array(final_by_task["taskA"]["test_nmse"]) <= eps)),
            "test_B": bool(np.all(np.array(final_by_task["taskB"]["test_nmse"]) <= eps)),
        }

    diag = diagnostics(model, arrays, inv)
    ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
    torch.save(model.state_dict(), ck)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    return {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]), "updates_total": updates_run, "first_both_gate_update": first_both, "both_val_pass_final": both_val_pass, "eps_gate": eps_gate, "initial_w_spectrum": spectrum, "fingerprint": fingerprint, "align_proj": align_proj, "variant": arm, "trajectory": trajectory, "loss_series": losses, "loss_var_1000": loss_var_1000, "loss_spike_count_1000": loss_spike_count_1000,
        "params": int(sum(p.numel() for p in model.parameters())),
        "final_by_task": final_by_task, "final_combined_test_mean": float(combined), "both_tasks_test_pass": both_pass,
        "task_test_pass_count": int(final_by_task["taskA"]["test_pass"]) + int(final_by_task["taskB"]["test_pass"]),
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
            print(f"[{len(results)}/{len(tasks)}] {rec['run_id']} passA={fb['taskA']['test_pass']} passB={fb['taskB']['test_pass']} A={fb['taskA']['test_mean']:.4e} B={fb['taskB']['test_mean']:.4e} combined={rec['final_combined_test_mean']:.4e} cosAB={rec['diagnostics']['cos_AB']:+.3f} updates={rec['updates_total']} both_val={rec['both_val_pass_final']} cpu={rec['cpu_seconds']:.2f}s", flush=True)
    records = [results[f"H06OJ_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "arm", "seed", "task_test_pass_count", "both_tasks_test_pass", "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "combined_test_mean", "updates_run", "first_both_gate_update", "both_val_pass_final", "cos_AB", "min_principal_angle_deg", "proj_B_on_UA4", "profile_overlap_A_vs_B", "top4_jaccard_A_vs_B", "effective_neurons_A", "effective_neurons_B", "effective_temporal_paths_A", "effective_temporal_paths_B", "w_l1_mass", "effective_rank_w", "params", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb, dg = r["final_by_task"], r["diagnostics"]
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"],
                "task_test_pass_count": r["task_test_pass_count"], "both_tasks_test_pass": r["both_tasks_test_pass"],
                "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"],
                "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "updates_run": r["updates_total"], "first_both_gate_update": (r["first_both_gate_update"] if r["first_both_gate_update"] is not None else ""), "both_val_pass_final": r["both_val_pass_final"],
                "cos_AB": dg["cos_AB"], "min_principal_angle_deg": dg["min_principal_angle_deg"], "proj_B_on_UA4": dg["proj_B_on_UA4"],
                "profile_overlap_A_vs_B": dg["profile_overlap_A_vs_B"], "top4_jaccard_A_vs_B": dg["top4_jaccard_A_vs_B"],
                "effective_neurons_A": dg["effective_neurons_A"], "effective_neurons_B": dg["effective_neurons_B"],
                "effective_temporal_paths_A": dg["effective_temporal_paths_A"], "effective_temporal_paths_B": dg["effective_temporal_paths_B"],
                "w_l1_mass": dg["w_l1_mass"], "effective_rank_w": dg["effective_rank_w"],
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
            "both_val_pass_count": int(sum(r["both_val_pass_final"] for r in rs)),
            "first_both_gate_median": float(statistics.median([r["first_both_gate_update"] if r["first_both_gate_update"] is not None else int(cfg["arm_updates"].get(arm, 10000)) + 1 for r in rs])),
            "median_updates_run": med(lambda r: r["updates_total"]),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "both_tasks_pass_count": int(sum(r["both_tasks_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "median_cos_AB": med(lambda r: r["diagnostics"]["cos_AB"]),
            "median_min_principal_angle_deg": med(lambda r: r["diagnostics"]["min_principal_angle_deg"]),
            "median_proj_B_on_UA4": med(lambda r: r["diagnostics"]["proj_B_on_UA4"]),
            "median_profile_overlap_A_vs_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_top4_jaccard_A_vs_B": med(lambda r: r["diagnostics"]["top4_jaccard_A_vs_B"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_effective_temporal_paths_A": med(lambda r: r["diagnostics"]["effective_temporal_paths_A"]),
            "median_effective_temporal_paths_B": med(lambda r: r["diagnostics"]["effective_temporal_paths_B"]),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),

            "params": int(rs[0]["params"]), "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    by = {}
    for r in records:
        by[(int(r["seed"]), r["arm"])] = float(r["final_combined_test_mean"])
    w_seeds = sorted(set(k[0] for k in by))
    variants = sorted(set(k[1] for k in by))
    grand = float(np.mean(list(by.values())))
    m_i = {ws: float(np.mean([by[(ws, o)] for o in variants])) for ws in w_seeds}
    n_j = {o: float(np.mean([by[(ws, o)] for ws in w_seeds])) for o in variants}
    ss_init = float(len(variants) * sum((m - grand) ** 2 for m in m_i.values()))
    ss_var = float(len(w_seeds) * sum((n - grand) ** 2 for n in n_j.values()))
    ss_tot = float(sum((x - grand) ** 2 for x in by.values()))
    ss_res = float(max(ss_tot - ss_init - ss_var, 0.0))
    eta_init = ss_init / ss_tot if ss_tot > 0 else 0.0
    eta_var = ss_var / ss_tot if ss_tot > 0 else 0.0
    eta_res = ss_res / ss_tot if ss_tot > 0 else 0.0
    if eta_var >= 0.5:
        overall_v = "H06_ORIENTATION_DRIVEN_EXPLORATORY"
    elif eta_init >= 0.5 and eta_init > eta_var:
        overall_v = "H06_SEED_DRIVEN_EXPLORATORY"
    else:
        overall_v = "H06_VARIANCE_UNEXPLAINED_EXPLORATORY"
    criteria = {
        "cell_values": {f"s{ws}_{o}": by[(ws, o)] for ws in w_seeds for o in variants},
        "ss_init": ss_init, "ss_variant": ss_var, "ss_res": ss_res, "ss_tot": ss_tot,
        "eta2_init": eta_init, "eta2_variant": eta_var, "eta2_res": eta_res,
        "both_val_pass_count": int(sum(1 for r in records if r["both_val_pass_final"])),
        "eps02_both_val_count": int(sum(1 for r in records if r["eps_gate"]["0.02"]["val_A"] and r["eps_gate"]["0.02"]["val_B"])),
    }
    def _med(arm_name):
        return float(np.median([r["final_combined_test_mean"] for r in records if r["arm"] == arm_name]))

    order_results = {}
    for o in (1, 2):
        b = _med("ORD%d_BASE" % o)
        a5 = _med("ORD%d_A050" % o)
        a10 = _med("ORD%d_A100" % o)
        order_results[str(o)] = {"base": b, "a050": a5, "a100": a10, "causal_050": bool(a5 < b), "causal_100": bool(a10 < b), "robust": bool(a5 < b and a10 < b)}
    robust = all(x["robust"] for x in order_results.values())
    base_runs = [r for r in records if r["arm"].endswith("BASE")]
    proj = [float(r["align_proj"]) for r in base_runs]
    comb = [float(r["final_combined_test_mean"]) for r in base_runs]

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
        rx, ry = rk(xs), rk(ys)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
        return float(num / den) if den > 0 else 0.0

    rho_proj = _sp(proj, comb)
    predicts = bool(abs(rho_proj) >= 0.7)
    criteria = {"order_results": order_results, "base_align_proj_vs_combined_spearman": rho_proj, "subspace_predicts": predicts}
    verdicts = {
        "robust_alignment": "H06_ORDER_COND_ALIGNMENT_ROBUST_EXPLORATORY" if robust else "H06_ORDER_COND_ALIGNMENT_NOT_ROBUST_EXPLORATORY",
        "subspace_prediction": "H06_ALIGNED_SUBSPACE_PREDICTS_EXPLORATORY" if predicts else "H06_ALIGNED_SUBSPACE_NOT_PREDICTS_EXPLORATORY",
    }
    verdicts["overall"] = verdicts["robust_alignment"]
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_joint_long_budget",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 12, "prior_learning_attempts": 3299,
        "cumulative_learning_attempts": 3323, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "epsilon_gate_both_val_counts": {eps: {arm: int(sum(1 for r in records if r["arm"] == arm and r["eps_gate"][eps]["val_A"] and r["eps_gate"][eps]["val_B"])) for arm in cfg["arms"]} for eps in ("0.02", "0.05")},
        "limits": "Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch ARC-style core width14 horizon6 196 params, per-arm budgets JOINT_5K=5000 / JOINT_10K=10000 / JOINT_GATE_STOP=10000 with gate checks every250 and early stop at first both-gate / JOINT_10K_LR_HALF=10000 at lr0.0005, 4 armsx3 fresh seeds,6 parallel CPU workers; single-neuron ablation/boundary and one-point gradient diagnostics only; verifier replays full training trajectories including gate checks; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
