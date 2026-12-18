"""Independent verifier for h16_sync_replay_v9 (full training replay + diagnostics, parallel)."""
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
from src.h16_sync_model_v5 import CoupledSyncARCV5  # noqa: E402
from src.h16_sync_model import N_HIDDEN  # noqa: E402
from src.h10_arc_jepa_v2_model import phi as _phi  # noqa: E402
OUT = ROOT / "experiments" / "h16_sync_replay_v9"
CFG = ROOT / "configs" / "h16_sync_replay_v9.json"
MAN = OUT / "h16v9_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h16_sync_replay_v9"))
DATASET_PATH = ARCH / "data" / "h16v9_dataset.npz"
CONTROL_ARMS = ("AUX_REPLAY_TRUE", "SYNC_BROKEN_REPLAY_TRUE")
PRIMARY_ARM = "SYNC_REPLAY"
REPLAY_ARMS = ("REPLAY_ONLY", "SYNC_REPLAY", "SYNC_TARGET_LOCK_REPLAY", "AUX_REPLAY_TRUE", "SYNC_BROKEN_REPLAY_TRUE")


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


ARM_MODULE = {
    "REPLAY_ONLY": "none",
    "SYNC_REPLAY": "sync",
    "SYNC_TARGET_LOCK_REPLAY": "lock",
    "AUX_REPLAY_TRUE": "aux",
    "SYNC_BROKEN_REPLAY_TRUE": "broken",
}


def create_model(arm, cfg, seed):
    torch.manual_seed(int(seed))
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    read_steps = tuple(int(v) for v in cfg["read_steps"])
    n_phase = int(cfg["n_phase"])
    module = ARM_MODULE[arm]
    model = CoupledSyncARCV5(
        width, horizon, seed,
        sync=module in ("sync", "lock", "broken"),
        aux=module == "aux",
        n_phase=n_phase,
        phase_mode=("broken" if module == "broken" else "real"),
        cut=False, read_steps=read_steps,
    )
    if module == "aux":
        assert model.aux is not None and model.sync is None
    elif module in ("sync", "lock", "broken"):
        assert model.sync is not None and model.aux is None
        assert model.phase_mode == ("broken" if module == "broken" else "real")
    else:
        assert model.sync is None and model.aux is None
    return model


def phase_flags(arm, phase):
    if phase == 1 or arm == "REPLAY_ONLY":
        return False, False
    module = ARM_MODULE[arm]
    return module in ("sync", "lock", "broken"), module == "aux"


def nmse_out(pred, target, inv):
    return np.mean((pred - target) ** 2, axis=0) * inv


def forward_np(model, x_np, sync_active, aux_active):
    with torch.no_grad():
        pred, _ = model(torch.tensor(x_np, dtype=torch.float32), sync_active=sync_active, aux_active=aux_active)
    return pred.numpy().astype(np.float64)


def forward_intervene(model, x_np, sync_active, aux_active, neuron_ablate=None, temporal_boundary=None):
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
    for task in ("taskA", "taskB"):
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
    phase_order = None
    target_err = None
    if model.sync is not None and eval_sync:
        x_c = torch.tensor(arrays["x_validation_taskB"], dtype=torch.float32)
        h = x_c
        theta = model.sync.init_state(x_c.shape[0])
        order, terr = [], []
        with torch.no_grad():
            for step in range(1, model.horizon + 1):
                h = _phi(h @ model.W.T)
                src = h[:, model.sync.perm] if model.phase_mode == "broken" else h
                obs = torch.tanh(src @ model.sync.P_obs.T)
                theta = theta + model.sync.dt * (model.sync.omega + model.sync.kappa * torch.sin(obs - theta))
                cos_m = torch.cos(theta).mean(dim=1)
                sin_m = torch.sin(theta).mean(dim=1)
                order.append(float(torch.sqrt(cos_m * cos_m + sin_m * sin_m).mean().item()))
                terr.append(float(torch.abs(torch.sin(math.pi * step / 6.0 - theta)).mean().item()))
                inj = model.sync.gate * ((model.sync.alpha * torch.cos(theta)) @ model.sync.P_inj.T)
                h = h + inj
        phase_order = float(np.mean(order))
        target_err = float(np.mean(terr))
    return {
        "profile_overlap_A_vs_B": float(np.sum(np.minimum(profs[0], profs[1]))),
        "top4_jaccard_A_vs_B": jaccard(tops[0], tops[1]),
        "effective_neurons_A": effs[0], "effective_neurons_B": effs[1],
        "effective_temporal_paths_A": paths[0], "effective_temporal_paths_B": paths[1],
        "phase_order_parameter": phase_order, "target_phase_error": target_err,
        "w_l1_mass": float(np.mean(np.abs(w))), "effective_rank_w": eff_rank,
    }


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {"raw_train": data["raw_train"], "raw_validation": data["raw_validation"], "raw_test": data["raw_test"]}
    for task_name, fam, tid in (("taskA", "order_easy", 0), ("taskB", "static", 1)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{fam}_{split}"]
        for split in ("train", "validation", "test"):
            arrays[f"x_{split}_{task_name}"] = embed(data[f"raw_{split}"], width, tid)
    inv = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB")}
    arm, seed = rec["arm"], int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
        return {"rid": rid, "bad": [["checkpoint_hash"]], "maxd": maxd}
    model = create_model(arm, cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    rng = np.random.default_rng(seed + 900000)
    batch, clip = int(cfg["batch"]), float(cfg["clip"])
    inv_t = {t: torch.tensor(inv[t], dtype=torch.float32) for t in ("taskA", "taskB")}
    lock_coef = float(cfg["lock_coef"])
    xtrA_all = torch.tensor(arrays["x_train_taskA"], dtype=torch.float32)
    ytrA_all = torch.tensor(arrays["y_taskA_train"], dtype=torch.float32)
    for phase, task_name, n_upd in ((1, "taskA", int(cfg["phase1_updates"])), (2, "taskB", int(cfg["phase2_updates"]))):
        sync_active, aux_active = phase_flags(arm, phase)
        xtr = torch.tensor(arrays[f"x_train_{task_name}"], dtype=torch.float32)
        ytr = torch.tensor(arrays[f"y_{task_name}_train"], dtype=torch.float32)
        for _ in range(n_upd):
            idx = rng.integers(0, len(xtr), batch)
            xb = xtr[torch.from_numpy(idx)]
            yb = ytr[torch.from_numpy(idx)]
            opt.zero_grad()
            if arm == "SYNC_TARGET_LOCK_REPLAY" and sync_active:
                pred, _, lock = model.forward_time_lock(xb, sync_active=True, aux_active=False)
                loss = (((pred - yb) ** 2) * inv_t[task_name]).mean() + lock_coef * lock
            else:
                pred, _ = model(xb, sync_active=sync_active, aux_active=aux_active)
                loss = (((pred - yb) ** 2) * inv_t[task_name]).mean()
            if phase == 2 and arm in REPLAY_ARMS:
                idxA = rng.integers(0, len(xtrA_all), batch)
                xbA = xtrA_all[torch.from_numpy(idxA)]
                ybA = ytrA_all[torch.from_numpy(idxA)]
                predA, _ = model(xbA, sync_active=sync_active, aux_active=aux_active)
                lossA = (((predA - ybA) ** 2) * inv_t["taskA"]).mean()
                loss = 0.5 * loss + 0.5 * lossA
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if phase == 1:
            phase1_eval = {}
            for split in ("validation", "test"):
                pred = forward_np(model, arrays[f"x_{split}_taskA"], sync_active, aux_active)
                nm = nmse_out(pred, arrays[f"y_taskA_{split}"], inv["taskA"])
                tag = "val" if split == "validation" else "test"
                phase1_eval[f"phase1_A_{tag}_mean"] = float(np.mean(nm))
                phase1_eval[f"phase1_A_{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
                d = float(np.max(np.abs(nm - np.array(rec[f"phase1_A_{tag}_nmse"]))))
                maxd = max(maxd, d, abs(float(np.mean(nm)) - rec[f"phase1_A_{tag}_mean"]))
                if d > 1e-6:
                    bad.append(["phase1_nmse", tag, d])
                if bool(np.all(nm <= float(cfg["gate"]))) != bool(rec[f"phase1_A_{tag}_pass"]):
                    bad.append(["phase1_pass", tag])
    sync_ev, aux_ev = phase_flags(arm, 2)
    if bool(sync_ev) != bool(rec["eval_sync_active"]) or bool(aux_ev) != bool(rec["eval_aux_active"]):
        bad.append(["eval_flags"])
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            pred = forward_np(model, arrays[f"x_{split}_{task_name}"], sync_ev, aux_ev)
            nm = nmse_out(pred, arrays[f"y_{task_name}_{split}"], inv[task_name])
            tag = "val" if split == "validation" else "test"
            rv = rec["final_by_task"][task_name]
            d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
            maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
            if d > 1e-6:
                bad.append(["nmse", task_name, tag, d])
            if bool(np.all(nm <= float(cfg["gate"]))) != bool(rv[f"{tag}_pass"]):
                bad.append(["pass", task_name, tag])
    diag = diagnostics(model, arrays, inv, sync_ev, aux_ev)
    for k, v in diag.items():
        rv = rec["diagnostics"][k]
        if v is None or rv is None:
            if (v is None) != (rv is None):
                bad.append(["diag_none", k])
            continue
        d = abs(v - float(rv))
        maxd = max(maxd, d)
        if d > 1e-6:
            bad.append(["diag", k, d])
    saved = torch.load(ck, map_location="cpu")
    sd = model.state_dict()
    ck_diff = max(float(torch.max(torch.abs(saved[k] - sd[k])).item()) for k in saved)
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-6:
        bad.append(["checkpoint_state", ck_diff])
    params = int(sum(p.numel() for p in model.parameters()))
    if params != int(rec["params"]):
        bad.append(["params", params, rec["params"]])
    return {"rid": rid, "bad": bad, "maxd": maxd}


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
    ab = [
        r["relative_path"] for r in arch
        if not (ARCH / r["relative_path"]).is_file()
        or str((ARCH / r["relative_path"]).stat().st_size) != r["bytes"]
        or raw_hash(ARCH / r["relative_path"]) != r["sha256"]
    ]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 31, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H16V9_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 15 else [["grid", len(runs)]]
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
        with ProcessPoolExecutor(max_workers=int(cfg["workers"])) as ex:
            for res in ex.map(verify_one, tasks):
                maxd = max(maxd, res["maxd"])
                if res["bad"]:
                    qb.extend([res["rid"], res["bad"][:4]])
    check("full_training_checkpoint_metrics_and_diagnostics_replay", len(qb) == 0 and maxd <= 1e-6, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs),
            "A_val_pass_count": int(sum(r["final_by_task"]["taskA"]["val_pass"] for r in rs)),
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_val_pass_count": int(sum(r["final_by_task"]["taskB"]["val_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "task_val_pass_count": int(sum(int(r["final_by_task"][t]["val_pass"]) for r in rs for t in ("taskA", "taskB"))),
            "task_test_pass_count": int(sum(r["task_test_pass_count"] for r in rs)),
            "both_tasks_pass_count": int(sum(r["both_tasks_test_pass"] for r in rs)),
            "phase1_A_test_pass_count": int(sum(r["phase1_A_test_pass"] for r in rs)),
            "median_phase1_A_test_mean": med(lambda r: r["phase1_A_test_mean"]),
            "median_forgetting_factor": med(lambda r: r["final_by_task"]["taskA"]["test_mean"] / max(r["phase1_A_test_mean"], 1e-12)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "median_profile_overlap_A_vs_B": med(lambda r: r["diagnostics"]["profile_overlap_A_vs_B"]),
            "median_top4_jaccard_A_vs_B": med(lambda r: r["diagnostics"]["top4_jaccard_A_vs_B"]),
            "median_effective_neurons_A": med(lambda r: r["diagnostics"]["effective_neurons_A"]),
            "median_effective_neurons_B": med(lambda r: r["diagnostics"]["effective_neurons_B"]),
            "median_effective_temporal_paths_A": med(lambda r: r["diagnostics"]["effective_temporal_paths_A"]),
            "median_effective_temporal_paths_B": med(lambda r: r["diagnostics"]["effective_temporal_paths_B"]),
            "median_phase_order_parameter": (med(lambda r: r["diagnostics"]["phase_order_parameter"]) if rs[0]["diagnostics"]["phase_order_parameter"] is not None else None),
            "median_target_phase_error": (med(lambda r: r["diagnostics"]["target_phase_error"]) if rs[0]["diagnostics"]["target_phase_error"] is not None else None),
            "median_w_l1_mass": med(lambda r: r["diagnostics"]["w_l1_mass"]),
            "median_effective_rank_w": med(lambda r: r["diagnostics"]["effective_rank_w"]),
            "params": int(rs[0]["params"]), "sync_params": int(rs[0]["sync_params"]), "aux_params": int(rs[0]["aux_params"]),
            "median_cpu_seconds": med(lambda r: r["cpu_seconds"]),
        }
    base = summary["REPLAY_ONLY"]
    criteria, verdicts = {}, {}
    for arm in cfg["arms"]:
        if arm == "REPLAY_ONLY":
            continue
        a = summary[arm]
        ret = bool(a["median_A_test_mean"] < base["median_A_test_mean"] and a["A_test_pass_count"] >= base["A_test_pass_count"])
        acq = bool(a["median_B_test_mean"] <= base["median_B_test_mean"] and a["B_test_pass_count"] >= base["B_test_pass_count"])
        comp = bool(a["both_tasks_pass_count"] >= base["both_tasks_pass_count"] and a["median_combined_test_mean"] < base["median_combined_test_mean"])
        p1 = bool(a["phase1_A_test_pass_count"] == 3 and base["phase1_A_test_pass_count"] == 3)
        supported = bool(p1 and ret and acq and comp)
        criteria[arm] = {"phase1_A_learned": p1, "retention_improved": ret, "acquisition_preserved": acq, "composite_improved": comp, "arm_supported": supported}
        bb = summary["BASELINE"]
        criteria[arm]["descriptive_vs_baseline"] = {
            "A_lower": bool(a["median_A_test_mean"] < bb["median_A_test_mean"]),
            "B_le": bool(a["median_B_test_mean"] <= bb["median_B_test_mean"]),
            "combined_lower": bool(a["median_combined_test_mean"] < bb["median_combined_test_mean"]),
            "A_pass_ge": bool(a["A_test_pass_count"] >= bb["A_test_pass_count"]),
            "B_pass_ge": bool(a["B_test_pass_count"] >= bb["B_test_pass_count"]),
        }
        verdicts[arm] = f"H16V9_{arm}_SUPPORTED" if supported else f"H16V9_{arm}_NOT_SUPPORTED"
    sync_specific = bool(criteria[PRIMARY_ARM]["arm_supported"] and not any(criteria[a]["arm_supported"] for a in CONTROL_ARMS))
    verdicts["sync_specific"] = "H16_SYNC_REPLAY_SPECIFIC_EFFECT_V8_SUPPORTED" if sync_specific else "H16_SYNC_REPLAY_SPECIFIC_EFFECT_V8_NOT_SUPPORTED"
    verdicts["overall"] = "H16_SYNC_REPLAY_V8_SUPPORTED" if sync_specific else "H16_SYNC_REPLAY_V8_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 15 or ana["prior_learning_attempts"] != 2615 or ana["cumulative_learning_attempts"] != 2630:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} criteria={criteria} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h16_sync_replay_v9", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 15,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
