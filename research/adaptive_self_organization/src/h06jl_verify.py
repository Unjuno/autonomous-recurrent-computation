"""Independent verifier for h06_joint_long_budget_v1 (full training replay + diagnostics, parallel)."""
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
from src.h16_sync_model import CoupledSyncARC, N_HIDDEN  # noqa: E402
from src.h10_arc_jepa_v2_model import phi as _phi  # noqa: E402
OUT = ROOT / "experiments" / "h06_joint_long_budget_v1"
CFG = ROOT / "configs" / "h06_joint_long_budget_v1.json"
MAN = OUT / "h06jl_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_joint_long_budget_v1"))
DATASET_PATH = ARCH / "data" / "h06jl_dataset.npz"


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


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    width = int(cfg["width"])
    arrays = {}
    for task_name, tid in (("taskA", 0), ("taskB", 1)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            x = np.zeros((len(data[f"raw_{split}"]), width))
            x[:, 0] = 0.5 * data[f"raw_{split}"][:, 0]
            x[:, 1] = 0.5 * data[f"raw_{split}"][:, 1]
            x[:, 2 + tid] = 0.5
            arrays[f"x_{split}_{task_name}"] = x
    inv = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in ("taskA", "taskB")}
    arm, seed = rec["arm"], int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
        return {"rid": rid, "bad": [["checkpoint_hash"]], "maxd": maxd}
    model = create_model(cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["arm_learning_rates"].get(arm, cfg["learning_rate"])))
    rng = np.random.default_rng(seed + 900000)
    batch, clip = int(cfg["batch"]), float(cfg["clip"])
    inv_t = {t: torch.tensor(inv[t], dtype=torch.float32) for t in ("taskA", "taskB")}
    xtrA = torch.tensor(arrays["x_train_taskA"], dtype=torch.float32)
    ytrA = torch.tensor(arrays["y_taskA_train"], dtype=torch.float32)
    xtrB = torch.tensor(arrays["x_train_taskB"], dtype=torch.float32)
    ytrB = torch.tensor(arrays["y_taskB_train"], dtype=torch.float32)
    gate_interval = int(cfg["gate_check_interval"])
    n_upd = int(cfg["arm_updates"][arm])
    first_both = None
    updates_run = 0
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
        loss = 0.5 * lossA + 0.5 * lossB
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
    if first_both != rec["first_both_gate_update"]:
        bad.append(["first_both_gate", first_both, rec["first_both_gate_update"]])
    if updates_run != int(rec["updates_total"]):
        bad.append(["updates_run", updates_run, rec["updates_total"]])
    bvf = bool(
        np.all(nmse_out(forward_np(model, arrays["x_validation_taskA"]), arrays["y_taskA_validation"], inv["taskA"]) <= float(cfg["gate"]))
        and np.all(nmse_out(forward_np(model, arrays["x_validation_taskB"]), arrays["y_taskB_validation"], inv["taskB"]) <= float(cfg["gate"]))
    )
    if bvf != bool(rec["both_val_pass_final"]):
        bad.append(["both_val_pass_final"])
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            nm = nmse_out(forward_np(model, arrays[f"x_{split}_{task_name}"]), arrays[f"y_{task_name}_{split}"], inv[task_name])
            tag = "val" if split == "validation" else "test"
            rv = rec["final_by_task"][task_name]
            d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
            maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
            if d > 1e-6:
                bad.append(["nmse", task_name, tag, d])
            if bool(np.all(nm <= float(cfg["gate"]))) != bool(rv[f"{tag}_pass"]):
                bad.append(["pass", task_name, tag])
    if task_updates != rec["task_updates"]:
        bad.append(["task_updates", task_updates, rec["task_updates"]])
    diag = diagnostics(model, arrays, inv)
    for k, v in diag.items():
        d = abs(v - float(rec["diagnostics"][k]))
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
    if gstep != int(rec["updates_total"]):
        bad.append(["updates_total"])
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 28, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06JL_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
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
            "both_val_pass_count": int(sum(r["both_val_pass_final"] for r in rs)),
            "first_both_gate_median": float(statistics.median([r["first_both_gate_update"] if r["first_both_gate_update"] is not None else int(cfg["arm_updates"][arm]) + 1 for r in rs])),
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
    ref = summary["JOINT_5K"]
    criteria = {}
    for arm in cfg["arms"]:
        if arm == "JOINT_5K":
            continue
        a = summary[arm]
        bps = bool(a["both_tasks_pass_count"] > ref["both_tasks_pass_count"])
        cl = bool(a["median_combined_test_mean"] < ref["median_combined_test_mean"])
        criteria[arm] = {"both_pass_superior": bps, "combined_lower": cl, "budget_supported": bool(bps and cl)}
    criteria["long_budget_improved"] = criteria["JOINT_10K"]["budget_supported"]
    criteria["gate_stop_efficient"] = bool(
        summary["JOINT_GATE_STOP"]["median_updates_run"] < float(cfg["arm_updates"]["JOINT_10K"])
        and summary["JOINT_GATE_STOP"]["both_val_pass_count"] >= summary["JOINT_10K"]["both_val_pass_count"]
        and summary["JOINT_GATE_STOP"]["median_combined_test_mean"] <= summary["JOINT_10K"]["median_combined_test_mean"]
    )
    criteria["half_lr_not_worse"] = bool(
        summary["JOINT_10K_LR_HALF"]["both_val_pass_count"] >= summary["JOINT_10K"]["both_val_pass_count"]
        and summary["JOINT_10K_LR_HALF"]["median_combined_test_mean"] <= summary["JOINT_10K"]["median_combined_test_mean"]
    )
    verdicts = {arm: ("H06JL_" + arm + ("_SUPPORTED" if criteria[arm]["budget_supported"] else "_NOT_SUPPORTED")) for arm in ("JOINT_10K", "JOINT_GATE_STOP", "JOINT_10K_LR_HALF")}
    verdicts["long_budget_improved"] = "H06_JOINT_LONG_BUDGET_IMPROVED" if criteria["long_budget_improved"] else "H06_JOINT_LONG_BUDGET_NOT_IMPROVED"
    verdicts["gate_stop_efficient"] = "H06_JOINT_GATE_STOP_EFFICIENT" if criteria["gate_stop_efficient"] else "H06_JOINT_GATE_STOP_NOT_EFFICIENT"
    verdicts["half_lr_not_worse"] = "H06_JOINT_HALF_LR_NOT_WORSE" if criteria["half_lr_not_worse"] else "H06_JOINT_HALF_LR_WORSE"
    verdicts["overall"] = "H06_JOINT_LONG_BUDGET_V1_SUPPORTED" if criteria["long_budget_improved"] else "H06_JOINT_LONG_BUDGET_V1_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 12 or ana["prior_learning_attempts"] != 2711 or ana["cumulative_learning_attempts"] != 2723:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_joint_long_budget_v1", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 12,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
