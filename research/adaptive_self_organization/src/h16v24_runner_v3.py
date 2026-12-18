"""H16/R18 sync mechanism v2 runner (wider phase bank, three-task cumulative retention, phase diagnostics; 15 fresh runs)."""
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
from src.h16_sync_model import N_HIDDEN  # noqa: E402
from src.h16_sync_model_v24 import CoupledSyncARCV24  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h16_sync_coupled_v24"
CONFIG_PATH = ROOT / "configs" / "h16_sync_coupled_v24.json"
MANIFEST_PATH = EXP_OUT / "h16v24_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h16_sync_coupled_v24"))
DATASET_PATH = ARCHIVE / "data" / "h16v24_dataset.npz"
VERSION = "h16_sync_coupled_v24"
TASKS = ("taskA", "taskB", "taskC")
CONTROL_ARMS = ("AUX_SAME_CAPACITY_H9", "SYNC_PHASE_BROKEN_K8")


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width, task_id):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    x[:, 2 + task_id] = 0.5
    return x


ARM_SPEC = {
    "BASELINE": {"module": "none"},
    "STATE_R4": {"module": "state"},
    "STATE_R4_BROKEN": {"module": "state", "broken": True},
    "STATE_R4_FIXED": {"module": "state", "fixed": True},
    "SCALAR_READOUT_R4": {"module": "scalar"},
}


def create_model(arm, cfg, seed):
    torch.manual_seed(int(seed))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    read_steps = tuple(int(v) for v in cfg["read_steps"])
    spec = ARM_SPEC[arm]
    module = spec["module"]
    n_phase = int(cfg["phase_counts"].get(arm, 4))
    model = CoupledSyncARCV24(
        width, horizon, seed,
        sync=module != "none",
        aux=False,
        n_phase=n_phase,
        phase_mode=("broken" if spec.get("broken") else "real"),
        cut=False,
        coupling="oscillator",
        injection_location=({"readout": "readout", "state": "state", "scalar": "scalar"}[module] if module != "none" else "state"),
        read_steps=read_steps,
    )
    if module == "none":
        assert model.sync is None
    else:
        assert model.sync is not None
        assert int(model.sync.n_phase) == n_phase
        if spec.get("broken"):
            assert model.phase_mode == "broken"
        if spec.get("fixed"):
            model.freeze_p_inj()
            assert model.sync.P_inj.requires_grad is False
    return model


def train_flags(arm, phase):
    if arm == "BASELINE":
        return False, False
    return (phase > 1), False


def eval_flags(arm):
    if arm == "BASELINE":
        return False, False
    return True, False


def nmse_out(pred, target, inv):
    return np.mean((pred - target) ** 2, axis=0) * inv


def forward_np(model, x_np, sync_active, aux_active):
    with torch.no_grad():
        pred, _ = model(torch.tensor(x_np, dtype=torch.float32), sync_active=sync_active, aux_active=aux_active)
    return pred.numpy().astype(np.float64)


def forward_intervene(model, x_np, sync_active, aux_active, neuron_ablate=None, temporal_boundary=None):
    from src.h10_arc_jepa_v2_model import phi as _phi
    x = torch.tensor(x_np, dtype=torch.float32)
    h = x
    theta = model.sync.init_state(x.shape[0]) if model.sync is not None else None
    outs = []
    with torch.no_grad():
        for step in range(1, model.horizon + 1):
            h = _phi(h @ model.W.T)
            if model.sync is not None and sync_active:
                theta, inj = model.sync.step(theta, h, model.phase_mode, model.cut)
                h = h + inj
            if model.aux is not None and aux_active:
                h = h + model.aux(h)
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


def diagnostics(model, arrays, inv, eval_sync, eval_aux):
    profs, tops, effs, paths = [], [], [], []
    for task in TASKS:
        x_val = arrays[f"x_validation_{task}"]
        y_val = arrays[f"y_{task}_validation"]
        base = nmse_out(forward_intervene(model, x_val, eval_sync, eval_aux), y_val, inv[task])
        I = np.empty((N_HIDDEN, 3))
        for j in range(N_HIDDEN):
            I[j] = nmse_out(forward_intervene(model, x_val, eval_sync, eval_aux, neuron_ablate=j), y_val, inv[task]) - base
        pos = np.maximum(I.mean(axis=1), 0.0)
        s = float(pos.sum())
        prof = pos / s if s > 0 else np.zeros(N_HIDDEN)
        eff, _ = entropy_eff(pos)
        profs.append(prof)
        tops.append(set(int(j) for j in np.argsort(-prof)[:4]))
        effs.append(float(eff))
        T = np.empty(5)
        for b in range(1, 6):
            T[b - 1] = float(np.mean(nmse_out(forward_intervene(model, x_val, eval_sync, eval_aux, temporal_boundary=b), y_val, inv[task]) - base))
        eff_paths, _ = entropy_eff(np.maximum(T, 0.0))
        paths.append(float(eff_paths))

    def jaccard(a, b):
        u = len(a | b)
        return float(len(a & b) / u) if u > 0 else 0.0

    w = model.W.detach().numpy().astype(np.float64)
    sv = np.linalg.svd(w, compute_uv=False)
    pp = sv * sv / max(float(np.sum(sv * sv)), 1e-300)
    nz = pp[pp > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if len(nz) else 0.0
    x_c = torch.tensor(arrays["x_validation_taskC"], dtype=torch.float32)
    phase_order = None
    phase_lock = None
    if model.sync is not None and eval_sync:
        from src.h10_arc_jepa_v2_model import phi as _phi
        h_ph = x_c
        theta_ph = model.sync.init_state(x_c.shape[0])
        order, lock = [], []
        with torch.no_grad():
            for step in range(1, model.horizon + 1):
                h_ph = _phi(h_ph @ model.W.T)
                src = h_ph[:, model.sync.perm] if model.phase_mode == "broken" else h_ph
                obs = torch.tanh(src @ model.sync.P_obs.T)
                lock.append(float(torch.abs(torch.sin(obs - theta_ph)).mean().item()))
                cos_m = torch.cos(theta_ph).mean(dim=1)
                sin_m = torch.sin(theta_ph).mean(dim=1)
                order.append(float(torch.sqrt(cos_m * cos_m + sin_m * sin_m).mean().item()))
                theta_ph, inj = model.sync.step(theta_ph, h_ph, model.phase_mode, model.cut)
                h_ph = h_ph + inj
        phase_order = float(np.mean(order))
        phase_lock = float(np.mean(lock))
    return {
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "profile_overlap_A_vs_C": float(np.sum(np.minimum(profs[0], profs[2]))),
        "profile_overlap_B_vs_C": float(np.sum(np.minimum(profs[1], profs[2]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "top4_jaccard_A_vs_C": jaccard(tops[0], tops[2]),
        "top4_jaccard_B_vs_C": jaccard(tops[1], tops[2]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1], "effective_neurons_C": effs[2],
        "effective_temporal_paths_A": paths[0], "effective_temporal_paths_B": paths[1], "effective_temporal_paths_C": paths[2],
        "phase_order_parameter": phase_order, "phase_locking_error": phase_lock,
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def run_one(task):
    arm, seed0 = task
    seed = int(seed0)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {"raw_train": data["raw_train"], "raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for tid, task_name in enumerate(TASKS):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
        for split in ("train", "validation", "test"):
            arrays[f"x_{split}_{task_name}"] = embed(data[f"raw_{split}"], width, tid)
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in TASKS}
    rid = f"H16V24_{arm}_s{seed}"
    wall0, cpu0 = time.perf_counter(), time.process_time()
    model = create_model(arm, cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    rng = np.random.default_rng(seed + 900000)
    batch, clip = int(cfg["batch"]), float(cfg["clip"])
    inv_t = {t: torch.tensor(arrays["inv"][t], dtype=torch.float32) for t in TASKS}
    n_upd = int(cfg["phase_updates"])
    for phase, task_name in enumerate(TASKS, start=1):
        sync_active, aux_active = train_flags(arm, phase)
        xtr = torch.tensor(arrays[f"x_train_{task_name}"], dtype=torch.float32)
        ytr = torch.tensor(arrays[f"y_{task_name}_train"], dtype=torch.float32)
        for _ in range(n_upd):
            idx = rng.integers(0, len(xtr), batch)
            xb = xtr[torch.from_numpy(idx)]
            yb = ytr[torch.from_numpy(idx)]
            opt.zero_grad()
            pred, _ = model(xb, sync_active=sync_active, aux_active=aux_active)
            loss = (((pred - yb) ** 2) * inv_t[task_name]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
    sync_ev, aux_ev = eval_flags(arm)
    final_by_task = {}
    for task_name in TASKS:
        for split in ("validation", "test"):
            pred = forward_np(model, arrays[f"x_{split}_{task_name}"], sync_ev, aux_ev)
            nm = nmse_out(pred, arrays[f"y_{task_name}_{split}"], arrays["inv"][task_name])
            tag = "val" if split == "validation" else "test"
            final_by_task.setdefault(task_name, {})
            final_by_task[task_name][f"{tag}_nmse"] = [float(v) for v in nm]
            final_by_task[task_name][f"{tag}_mean"] = float(np.mean(nm))
            final_by_task[task_name][f"{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
    combined = float(np.mean([final_by_task[t]["test_mean"] for t in TASKS]))
    all3 = bool(all(final_by_task[t]["test_pass"] for t in TASKS))
    diag = diagnostics(model, arrays, arrays["inv"], sync_ev, aux_ev)
    ck = ARCHIVE / "checkpoints" / f"{rid}.pt"
    torch.save(model.state_dict(), ck)
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    return {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": seed, "status": "ok",
        "width": width, "horizon": int(cfg["horizon"]),
        "phase_updates": n_upd, "updates_total": n_upd * len(TASKS),
        "n_phase": (model.sync.n_phase if model.sync is not None else 0),
        "params": int(sum(p.numel() for p in model.parameters())),
        "sync_params": (int(sum(p.numel() for p in model.sync.parameters())) if model.sync is not None else 0),
        "aux_params": (int(sum(p.numel() for p in model.aux.parameters())) if model.aux is not None else 0),
        "eval_sync_active": sync_ev, "eval_aux_active": aux_ev,
        "final_by_task": final_by_task,
        "final_combined_test_mean": combined, "all_three_test_pass": all3,
        "task_test_pass_count": int(sum(final_by_task[t]["test_pass"] for t in TASKS)),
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
            passes = "".join("1" if fb[t]["test_pass"] else "0" for t in TASKS)
            print(
                f"[{len(results)}/{len(tasks)}] {rec['run_id']} passABC={passes} A={fb['taskA']['test_mean']:.4e} "
                f"B={fb['taskB']['test_mean']:.4e} C={fb['taskC']['test_mean']:.4e} combined={rec['final_combined_test_mean']:.4e} "
                f"phase_order={rec['diagnostics']['phase_order_parameter']} lock_err={rec['diagnostics']['phase_locking_error']} cpu={rec['cpu_seconds']:.2f}s",
                flush=True,
            )
    records = [results[f"H16V24_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = [
        "run_id", "arm", "seed", "n_phase", "task_test_pass_count", "all_three_test_pass",
        "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "C_val_mean", "C_test_mean", "combined_test_mean",
        "overlap_A_B", "overlap_A_C", "overlap_B_C", "jaccard_A_B", "jaccard_A_C", "jaccard_B_C",
        "effective_neurons_A", "effective_neurons_B", "effective_neurons_C",
        "effective_temporal_paths_A", "effective_temporal_paths_B", "effective_temporal_paths_C",
        "phase_order_parameter", "phase_locking_error", "w_l1_mass", "effective_rank_w",
        "params", "sync_params", "aux_params", "cpu_seconds", "checkpoint", "checkpoint_sha256",
    ]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb, dg = r["final_by_task"], r["diagnostics"]
            wr.writerow({
                "run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"], "n_phase": r["n_phase"],
                "task_test_pass_count": r["task_test_pass_count"], "all_three_test_pass": r["all_three_test_pass"],
                "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"],
                "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"],
                "C_val_mean": fb["taskC"]["val_mean"], "C_test_mean": fb["taskC"]["test_mean"],
                "combined_test_mean": r["final_combined_test_mean"],
                "overlap_A_B": dg["profile_overlap_A_vs_B"], "overlap_A_C": dg["profile_overlap_A_vs_C"], "overlap_B_C": dg["profile_overlap_B_vs_C"],
                "jaccard_A_B": dg["top4_jaccard_A_vs_B"], "jaccard_A_C": dg["top4_jaccard_A_vs_C"], "jaccard_B_C": dg["top4_jaccard_B_vs_C"],
                "effective_neurons_A": dg["effective_neurons_A"], "effective_neurons_B": dg["effective_neurons_B"], "effective_neurons_C": dg["effective_neurons_C"],
                "effective_temporal_paths_A": dg["effective_temporal_paths_A"], "effective_temporal_paths_B": dg["effective_temporal_paths_B"], "effective_temporal_paths_C": dg["effective_temporal_paths_C"],
                "phase_order_parameter": dg["phase_order_parameter"], "phase_locking_error": dg["phase_locking_error"],
                "w_l1_mass": dg["w_l1_mass"], "effective_rank_w": dg["effective_rank_w"],
                "params": r["params"], "sync_params": r["sync_params"], "aux_params": r["aux_params"],
                "cpu_seconds": r["cpu_seconds"], "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"],
            })
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs),
            "A_val_pass_count": int(sum(r["final_by_task"]["taskA"]["val_pass"] for r in rs)),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_val_pass_count": int(sum(r["final_by_task"]["taskB"]["val_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_val_pass_count": int(sum(r["final_by_task"]["taskC"]["val_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "task_val_pass_count": int(sum(int(r["final_by_task"][t]["val_pass"]) for r in rs for t in TASKS)),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "all_three_pass_count": int(sum(r["all_three_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "median_overlap_A_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_overlap_A_C": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_C"]),
            "median_overlap_B_C": med(lambda r: r["diagnostics"]["profile_overlap_B_vs_C"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_effective_neurons_C": med(lambda r: r["diagnostics"]["effective_neurons_C"]),
            "median_effective_temporal_paths_A": med(lambda r: r["diagnostics"]["effective_temporal_paths_A"]),
            "median_effective_temporal_paths_B": med(lambda r: r["diagnostics"]["effective_temporal_paths_B"]),
            "median_effective_temporal_paths_C": med(lambda r: r["diagnostics"]["effective_temporal_paths_C"]),
            "median_phase_order_parameter": (med(lambda r: r["diagnostics"]["phase_order_parameter"]) if rs[0]["diagnostics"]["phase_order_parameter"] is not None else None),
            "median_phase_locking_error": (med(lambda r: r["diagnostics"]["phase_locking_error"]) if rs[0]["diagnostics"]["phase_locking_error"] is not None else None),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "params": int(rs[0]["params"]), "sync_params": int(rs[0]["sync_params"]), "aux_params": int(rs[0]["aux_params"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    base = summary["BASELINE"]
    criteria, verdicts = {}, {}
    for arm in cfg["arms"]:
        if arm == "BASELINE":
            continue
        a = summary[arm]
        ret = bool(
            a["median_A_test_mean"] < base["median_A_test_mean"]
            and a["median_B_test_mean"] < base["median_B_test_mean"]
            and a["A_test_pass_count"] >= base["A_test_pass_count"]
            and a["B_test_pass_count"] >= base["B_test_pass_count"]
        )
        acq = bool(a["median_C_test_mean"] <= base["median_C_test_mean"] and a["C_test_pass_count"] >= base["C_test_pass_count"])
        comp = bool(a["all_three_pass_count"] >= base["all_three_pass_count"] and a["median_combined_test_mean"] < base["median_combined_test_mean"])
        supported = bool(ret and acq and comp)
        criteria[arm] = {"old_tasks_retained": ret, "acquisition_preserved": acq, "composite_improved": comp, "arm_supported": supported}
        verdicts[arm] = f"H16V24_{arm}_SUPPORTED" if supported else f"H16V24_{arm}_NOT_SUPPORTED"
    state_ok = criteria["STATE_R4"]["arm_supported"]
    state_specific = bool(state_ok and not criteria["STATE_R4_BROKEN"]["arm_supported"] and not criteria["STATE_R4_FIXED"]["arm_supported"])
    scalar_effect = bool(
        criteria["SCALAR_READOUT_R4"]["arm_supported"]
        and summary["SCALAR_READOUT_R4"]["median_combined_test_mean"] < summary["STATE_R4"]["median_combined_test_mean"]
    )
    verdicts["state_specific"] = "H16_STATE_SPECIFIC" if state_specific else "H16_STATE_NOT_SPECIFIC"
    verdicts["scalar_effect"] = "H16_SCALAR_BETTER_THAN_STATE" if scalar_effect else "H16_SCALAR_NOT_BETTER_THAN_STATE"
    verdicts["overall"] = "H16_STATE_INJECTION_V1_SUPPORTED" if state_specific else "H16_STATE_INJECTION_V1_NOT_SUPPORTED"
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_sync_readout_three_task",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 15, "prior_learning_attempts": 2872,
        "cumulative_learning_attempts": 2887, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "scalar_vs_state_combined_medians": {"SCALAR_READOUT_R4": summary["SCALAR_READOUT_R4"]["median_combined_test_mean"], "STATE_R4": summary["STATE_R4"]["median_combined_test_mean"]},
        "limits": "Synthetic shared-basis three-task quadratic proxy, ARC-style torch core width14 horizon6, readout-pair injection masks to h[12],h[13], rank4 (130 active) with phase-broken and fixed-P_inj readout controls plus full-state injection,5 armsx3 fresh seeds,6000 sequential updates (2000 per task),6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "criteria": criteria, "verdicts": verdicts, "k8_vs_k4_combined_medians": analysis["k8_vs_k4_combined_medians"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
