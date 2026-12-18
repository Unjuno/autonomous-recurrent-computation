"""Independent verifier for h06_seed_variance_v2 (full training replay + diagnostics, parallel)."""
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
OUT = ROOT / "experiments" / "h06_seed_variance_v2"
CFG = ROOT / "configs" / "h06_seed_variance_v2.json"
MAN = OUT / "h06sv_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_seed_variance_v2"))
DATASET_PATH = ARCH / "data" / "h06sv_dataset.npz"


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
    for _k, _v in spectrum.items():
        if abs(_v - float(rec["initial_w_spectrum"][_k])) > 1e-9:
            bad.append(["spectrum", _k])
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
    losses = []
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
    first_losses = np.array(losses[:1000])
    loss_var_1000 = float(first_losses.var())
    _mu, _sd = float(first_losses.mean()), float(first_losses.std())
    loss_spike_count_1000 = int(np.sum(first_losses > _mu + 3.0 * _sd))
    final_nm = {}
    for task_name in ("taskA", "taskB"):
        for split in ("validation", "test"):
            nm = nmse_out(forward_np(model, arrays[f"x_{split}_{task_name}"]), arrays[f"y_{task_name}_{split}"], inv[task_name])
            tag = "val" if split == "validation" else "test"
            final_nm[(task_name, tag)] = nm
            rv = rec["final_by_task"][task_name]
            d = float(np.max(np.abs(nm - np.array(rv[f"{tag}_nmse"]))))
            maxd = max(maxd, d, abs(float(np.mean(nm)) - rv[f"{tag}_mean"]))
            if d > 1e-6:
                bad.append(["nmse", task_name, tag, d])
            if bool(np.all(nm <= float(cfg["gate"]))) != bool(rv[f"{tag}_pass"]):
                bad.append(["pass", task_name, tag])
    for eps in ("0.02", "0.05"):
        exp_eps = {
            "val_A": bool(np.all(final_nm[("taskA", "val")] <= float(eps))),
            "val_B": bool(np.all(final_nm[("taskB", "val")] <= float(eps))),
            "test_A": bool(np.all(final_nm[("taskA", "test")] <= float(eps))),
            "test_B": bool(np.all(final_nm[("taskB", "test")] <= float(eps))),
        }
        if exp_eps != rec["eps_gate"][eps]:
            bad.append(["eps_gate", eps])
    diag = diagnostics(model, arrays, inv)
    for k, v in diag.items():
        d = abs(v - float(rec["diagnostics"][k]))
        maxd = max(maxd, d)
        if d > 1e-6:
            bad.append(["diag", k, d])
    rec_traj = rec["trajectory"]
    if len(rec_traj) != len(trajectory):
        bad.append(["trajectory_len", len(rec_traj), len(trajectory)])
    else:
        for t1, t2 in zip(trajectory, rec_traj):
            td = max(
                abs(t1["cos_AB"] - float(t2["cos_AB"])),
                abs(t1["val_A"] - float(t2["val_A"])),
                abs(t1["val_B"] - float(t2["val_B"])),
                abs(t1["proj_B_on_UA4"] - float(t2["proj_B_on_UA4"])),
                abs(t1["sharpness"] - float(t2["sharpness"])),
                float(np.max(np.abs(np.array(t1["principal_angles_deg"]) - np.array(t2["principal_angles_deg"], dtype=float)))),
            )
            maxd = max(maxd, td)
            if int(t1["step"]) != int(t2["step"]) or td > 1e-6:
                bad.append(["trajectory", t1["step"], td])
                break
    rec_series = rec["loss_series"]
    if len(rec_series) != len(losses):
        bad.append(["loss_series_len", len(rec_series), len(losses)])
    else:
        _sd = float(np.max(np.abs(np.array(losses) - np.array(rec_series, dtype=float))))
        maxd = max(maxd, _sd)
        if _sd > 1e-6:
            bad.append(["loss_series", _sd])
    for _key, _val in (("loss_var_1000", loss_var_1000), ("loss_spike_count_1000", float(loss_spike_count_1000))):
        _d = abs(_val - float(rec[_key])); maxd = max(maxd, _d)
        if _d > 1e-9:
            bad.append([_key, _d])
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 21, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H06SV_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 20 else [["grid", len(runs)]]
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
    records_eps = list(recs.values())
    eps02_count = int(sum(1 for r in records_eps if r["eps_gate"]["0.02"]["val_A"] and r["eps_gate"]["0.02"]["val_B"]))
    strict_count = int(sum(1 for r in records_eps if r["both_val_pass_final"]))

    def spearman(xs, ys):
        def ranks(v):
            order = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0.0] * len(v)
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                avg = (i + j) / 2.0 + 1.0
                for k in range(i, j + 1):
                    rk[order[k]] = avg
                i = j + 1
            return rk
        rx, ry = ranks(xs), ranks(ys)
        mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
        num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
        den = math.sqrt(sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry))
        return float(num / den) if den > 0 else 0.0

    def early_features(r):
        pts = {int(p["step"]): p for p in r["trajectory"]}
        early = [p for p in r["trajectory"] if int(p["step"]) <= 1000]
        ls = np.array(r["loss_series"][:1000], dtype=float)
        last = np.array(r["loss_series"][-500:], dtype=float)
        ac = float(np.corrcoef(ls[:-1], ls[1:])[0, 1]) if ls.std() > 0 else 0.0
        return {
            "cos_500": float(pts[500]["cos_AB"]),
            "cos_1000": float(pts[1000]["cos_AB"]),
            "cos_mean_early": float(np.mean([float(p["cos_AB"]) for p in early])),
            "valA_1000": float(pts[1000]["val_A"]),
            "valB_1000": float(pts[1000]["val_B"]),
            "val_ratio_1000": float(pts[1000]["val_B"]) / max(float(pts[1000]["val_A"]), 1e-12),
            "loss_max_1000": float(ls.max()),
            "loss_var_1000": float(ls.var()),
            "loss_spike_timing_1000": float(int(np.argmax(ls))),
            "loss_autocorr_1000": ac,
            "loss_final_slope": float(np.polyfit(np.arange(len(last)), last, 1)[0]),
            "min_angle_500": float(min(pts[500]["principal_angles_deg"])),
            "min_angle_1000": float(min(pts[1000]["principal_angles_deg"])),
            "proj_500": float(pts[500]["proj_B_on_UA4"]),
            "proj_1000": float(pts[1000]["proj_B_on_UA4"]),
            "sharp_500": float(pts[500]["sharpness"]),
            "sharp_1000": float(pts[1000]["sharpness"]),
        }

    feats = [early_features(r) for r in records_eps]
    combined = [r["final_combined_test_mean"] for r in records_eps]
    rhos = {f: spearman([x[f] for x in feats], combined) for f in feats[0]}
    best_feature = max(rhos, key=lambda k: abs(rhos[k]))
    best_abs_rho = abs(rhos[best_feature])
    subset = list(cfg["multivariate_subset"])
    Xs = np.array([[x[f] for f in subset] for x in feats], dtype=float)
    ys = np.array(combined, dtype=float)
    mu, sd = Xs.mean(axis=0), Xs.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Zs = (Xs - mu) / sd
    loo = []
    for i in range(len(ys)):
        idx = [j for j in range(len(ys)) if j != i]
        Xt, yt = Zs[idx], ys[idx]
        xm, ym = Xt.mean(axis=0), float(yt.mean())
        beta = np.linalg.solve((Xt - xm).T @ (Xt - xm) + 1.0 * np.eye(len(subset)), (Xt - xm).T @ (yt - ym))
        loo.append(float(ym + (Zs[i] - xm) @ beta))
    loo = np.array(loo)
    ss_res = float(np.sum((ys - loo) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    loo_r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    loo_rho = spearman(loo.tolist(), ys.tolist())
    pass_combined = [r["final_combined_test_mean"] for r in records_eps if r["both_val_pass_final"]]
    fail_combined = [r["final_combined_test_mean"] for r in records_eps if not r["both_val_pass_final"]]
    criteria = {
        "eps02_both_val_count": eps02_count, "strict01_both_val_count": strict_count,
        "spearman_feature_vs_combined": rhos, "best_feature": best_feature, "best_abs_rho_uni": best_abs_rho,
        "multivariate_subset": subset, "loo_spearman": loo_rho, "loo_r2": loo_r2,
        "pass_seed_combined_mean": float(np.mean(pass_combined)) if pass_combined else None,
        "fail_seed_combined_mean": float(np.mean(fail_combined)) if fail_combined else None,
        "pass_seed_count": len(pass_combined),
    }
    verdicts = {
        "univariate": "H06_UNIVARIATE_PREDICTOR_FOUND_EXPLORATORY" if best_abs_rho >= 0.7 else "H06_UNIVARIATE_PREDICTOR_NOT_FOUND_EXPLORATORY",
        "multivariate_3feat": "H06_MULTIVARIATE_3FEAT_SUPPORTED_EXPLORATORY" if (loo_rho >= 0.7 and loo_r2 > 0.0) else "H06_MULTIVARIATE_3FEAT_NOT_SUPPORTED_EXPLORATORY",
    }
    verdicts["overall"] = verdicts["multivariate_3feat"]
    vb = []
    if ana["summary"] != summary or ana["criteria"] != criteria or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 20 or ana["prior_learning_attempts"] != 2798 or ana["cumulative_learning_attempts"] != 2818:
        vb.append("ledger")
    check("analysis_summary_criteria_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h06_seed_variance_v2", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "criteria": criteria, "new_learning_attempts": 10,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
