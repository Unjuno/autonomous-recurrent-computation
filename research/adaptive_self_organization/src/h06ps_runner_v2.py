"""H06/R05 partial shared-core plus low-rank correction runner (18 fresh runs)."""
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
EXP_OUT = ROOT / "experiments" / "h06_partial_sharing_v2"
CONFIG_PATH = ROOT / "configs" / "h06_partial_sharing_v2.json"
MANIFEST_PATH = EXP_OUT / "h06ps_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_partial_sharing_v2"))
VERSION = "h06_partial_sharing_v2"
TASKS = ("taskA", "taskB")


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


def initial_w(width, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(width, width)))
    return q * np.where(np.diag(r) >= 0, 1.0, -1.0)


def adam_multi(params, opts, grads, lr):
    norm = math.sqrt(sum(float(np.dot(g.ravel(), g.ravel())) for g in grads))
    if not math.isfinite(norm):
        raise FloatingPointError("non-finite grad norm")
    sc = min(1.0, 1.0 / max(norm, 1e-12))
    t = opts[0]["step"] + 1
    out = []
    for p, opt, g in zip(params, opts, grads):
        gs = g * sc
        m = 0.9 * opt["m"] + 0.1 * gs
        v = 0.999 * opt["v"] + 0.001 * gs * gs
        newp = p - lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
        opt.update(m=m, v=v, step=t)
        out.append(newp)
    return out, norm


def nmse(pred, target, inv, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * inv


def main():
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for rel, info in man["text_files"].items():
        if text_hash(REPO / rel) != info["sha256"]:
            raise SystemExit(f"text hash mismatch {rel}")
    ds = ARCHIVE / man["dataset"]["path"]
    if raw_hash(ds) != man["dataset"]["sha256_raw"]:
        raise SystemExit("dataset hash mismatch")
    data = dict(np.load(ds, allow_pickle=False))
    raw = {s: data[f"raw_{s}"] for s in ("train", "validation", "test")}
    y = {t: {s: data[f"{t}_{s}"] for s in ("train", "validation", "test")} for t in TASKS}
    inv = {t: 1.0 / y[t]["train"].var(axis=0, ddof=0) for t in TASKS}
    width = int(cfg["width"])
    horizon = int(cfg["horizon"])
    active = tuple(int(v) for v in cfg["active_times"])
    upd, batch, lr, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["learning_rate"]), float(cfg["gate"]), int(cfg["eval_interval"])
    scale = float(cfg["init_correction_scale"])
    x_task = {t: {s: embed(raw[s], width, i) for s in ("train", "validation", "test")} for i, t in enumerate(TASKS)}
    (ARCHIVE / "checkpoints").mkdir(parents=True, exist_ok=True)
    (ARCHIVE / "records").mkdir(parents=True, exist_ok=True)
    records = []
    total = len(cfg["groups"]) * len(cfg["model_seeds"])

    def eval_array(group, params_dict, task):
        if group.startswith("PARTIAL_"):
            w = params_dict["w0"] + params_dict[f"U_{task}"] @ params_dict[f"V_{task}"]
            c = params_dict["c"]
        elif group in ("FULL_SHARED", "DEDICATED_A", "DEDICATED_B"):
            w = params_dict["w0"]
            c = params_dict["c"]
        else:
            raise ValueError(group)
        out = {}
        for split in ("validation", "test"):
            nm = nmse(kernel_forward(x_task[task][split], w, c, horizon, "A2"), y[task][split], inv[task], active)
            out[split] = [float(v) for v in nm]
        return out

    def existing_valid(rid):
        rp = ARCHIVE / "records" / f"{rid}.json"
        if rp.is_file():
            rec = json.loads(rp.read_text(encoding="utf-8"))
            ck = ARCHIVE / rec.get("checkpoint", "")
            if rec.get("status") == "ok" and ck.is_file() and raw_hash(ck) == rec.get("checkpoint_sha256"):
                return rec
        return None

    for group in cfg["groups"]:
        for seed0 in cfg["model_seeds"]:
            seed = int(seed0)
            rid = f"H06PS_{group}_s{seed}"
            old = existing_valid(rid)
            if old is not None:
                records.append(old)
                print(f"skip existing {rid}", flush=True)
                continue
            wall0, cpu0 = time.perf_counter(), time.process_time()
            rng = np.random.default_rng(seed + 900000)
            hist = []
            w_init = initial_w(width, seed)
            if group in ("DEDICATED_A", "DEDICATED_B"):
                task = "taskA" if group == "DEDICATED_A" else "taskB"
                w = w_init.copy()
                c = np.zeros((width, 8))
                params = [w, c]
                opts = [{"m": np.zeros_like(p), "v": np.zeros_like(p), "step": 0} for p in params]
                hist.append({"update": 0, "val_nmse": {"validation": eval_array("FULL_SHARED", {"w0": w, "c": c}, task)["validation"]}})
                for step in range(1, upd + 1):
                    idx = rng.integers(0, len(x_task[task]["train"]), batch)
                    loss, gw, gc = kernel_loss_grad(x_task[task]["train"][idx], y[task]["train"][idx], params[0], params[1], horizon, active, inv[task], "A2")
                    if not math.isfinite(float(loss)):
                        raise FloatingPointError("non-finite loss")
                    params, _ = adam_multi(params, opts, [gw, gc], lr)
                    if step % ev == 0:
                        vm = nmse(kernel_forward(x_task[task]["validation"], params[0], params[1], horizon, "A2"), y[task]["validation"], inv[task], active)
                        hist.append({"update": step, "val_nmse": [float(v) for v in vm], "val_pass": bool(np.all(vm <= gate))})
                fv = nmse(kernel_forward(x_task[task]["validation"], params[0], params[1], horizon, "A2"), y[task]["validation"], inv[task], active)
                ft = nmse(kernel_forward(x_task[task]["test"], params[0], params[1], horizon, "A2"), y[task]["test"], inv[task], active)
                ck = ARCHIVE / "checkpoints" / f"{rid}.npz"
                np.savez_compressed(ck, w=params[0], c=params[1], update=np.array(upd, dtype=np.int64))
                params_count = int(params[0].size + params[1].size)
                physical_wiring = float(np.sum(np.abs(params[0])))
                effective_wiring = physical_wiring
                cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
                rec = {
                    "run_id": rid, "version": VERSION, "group": group, "rank": None, "seed": seed, "task": task,
                    "status": "ok", "updates": upd, "width": width, "horizon": horizon, "gate": gate,
                    "params": params_count, "physical_wiring_l1_sum": physical_wiring, "effective_task_wiring_l1_sum": effective_wiring,
                    "final_val_nmse": [float(v) for v in fv], "final_test_nmse": [float(v) for v in ft],
                    "final_val_pass": bool(np.all(fv <= gate)), "final_test_pass": bool(np.all(ft <= gate)),
                    "final_val_mean": float(np.mean(fv)), "final_test_mean": float(np.mean(ft)), "history": hist,
                    "cpu_seconds": cpu, "wall_seconds": wall, "checkpoint": f"checkpoints/{rid}.npz",
                    "checkpoint_sha256": raw_hash(ck), "generated_utc": datetime.now(timezone.utc).isoformat(),
                }
                (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                records.append(rec)
                print(f"[{len(records)}/{total}] {rid} pass={rec['final_test_pass']} mean={rec['final_test_mean']:.3e} params={params_count} cpu={cpu:.2f}s", flush=True)
                continue

            if group == "FULL_SHARED":
                rank = None
                params = [w_init.copy(), np.zeros((width, 8))]
                names = ["w0", "c"]
            else:
                rank = int(group.rsplit("R", 1)[1])
                rng_corr = np.random.default_rng(seed + 110000 + rank)
                params = [w_init.copy(), np.zeros((width, 8))]
                names = ["w0", "c"]
                for task in TASKS:
                    U = rng_corr.normal(scale=scale, size=(width, rank))
                    V = rng_corr.normal(scale=scale, size=(rank, width))
                    params.extend([U, V])
                    names.extend([f"U_{task}", f"V_{task}"])
            opts = [{"m": np.zeros_like(p), "v": np.zeros_like(p), "step": 0} for p in params]

            def unpack(ps):
                d = {n: p for n, p in zip(names, ps)}
                return d

            init_val = {t: eval_array(group, unpack(params), t)["validation"] for t in TASKS}
            hist.append({"update": 0, "val_nmse": init_val})
            for step in range(1, upd + 1):
                if group == "FULL_SHARED":
                    gws, gcs = [], []
                    for task in TASKS:
                        idx = rng.integers(0, len(x_task[task]["train"]), batch)
                        loss, gw, gc = kernel_loss_grad(x_task[task]["train"][idx], y[task]["train"][idx], unpack(params)["w0"], unpack(params)["c"], horizon, active, inv[task], "A2")
                        if not math.isfinite(float(loss)):
                            raise FloatingPointError("non-finite loss")
                        gws.append(gw)
                        gcs.append(gc)
                    grads = [0.5 * (gws[0] + gws[1]), 0.5 * (gcs[0] + gcs[1])]
                else:
                    d = unpack(params)
                    gws, gcs = {}, {}
                    for task in TASKS:
                        wt = d["w0"] + d[f"U_{task}"] @ d[f"V_{task}"]
                        idx = rng.integers(0, len(x_task[task]["train"]), batch)
                        loss, gw, gc = kernel_loss_grad(x_task[task]["train"][idx], y[task]["train"][idx], wt, d["c"], horizon, active, inv[task], "A2")
                        if not math.isfinite(float(loss)):
                            raise FloatingPointError("non-finite loss")
                        gws[task] = gw
                        gcs[task] = gc
                    grads = [0.5 * (gws["taskA"] + gws["taskB"]), 0.5 * (gcs["taskA"] + gcs["taskB"])]
                    for task in TASKS:
                        grads.append(0.5 * (gws[task] @ d[f"V_{task}"].T))
                        grads.append(0.5 * (d[f"U_{task}"].T @ gws[task]))
                params, _ = adam_multi(params, opts, grads, lr)
                if step % ev == 0:
                    d = unpack(params)
                    vm = {t: eval_array(group, d, t)["validation"] for t in TASKS}
                    vp = {t: bool(np.all(np.array(vm[t]) <= gate)) for t in TASKS}
                    hist.append({"update": step, "val_nmse": vm, "val_pass": vp})
            d = unpack(params)
            final_by_task = {}
            for task in TASKS:
                evs = eval_array(group, d, task)
                fv, ft = evs["validation"], evs["test"]
                final_by_task[task] = {
                    "val_nmse": fv, "test_nmse": ft,
                    "val_pass": bool(np.all(np.array(fv) <= gate)), "test_pass": bool(np.all(np.array(ft) <= gate)),
                    "val_mean": float(np.mean(fv)), "test_mean": float(np.mean(ft)),
                }
            ck = ARCHIVE / "checkpoints" / f"{rid}.npz"
            payload = {"w0": d["w0"], "c": d["c"], "update": np.array(upd, dtype=np.int64)}
            if group.startswith("PARTIAL_"):
                for task in TASKS:
                    payload[f"U_{task}"] = d[f"U_{task}"]
                    payload[f"V_{task}"] = d[f"V_{task}"]
            np.savez_compressed(ck, **payload)
            params_count = int(sum(p.size for p in params))
            physical_wiring = float(sum(np.sum(np.abs(p)) for n, p in d.items() if n != "c"))
            if group.startswith("PARTIAL_"):
                effective_wiring = float(sum(np.sum(np.abs(d["w0"] + d[f"U_{t}"] @ d[f"V_{t}"])) for t in TASKS))
            else:
                effective_wiring = float(2.0 * np.sum(np.abs(d["w0"])))
            cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
            rec = {
                "run_id": rid, "version": VERSION, "group": group, "rank": rank, "seed": seed, "task": None,
                "status": "ok", "updates": upd, "width": width, "horizon": horizon, "gate": gate,
                "params": params_count, "physical_wiring_l1_sum": physical_wiring, "effective_task_wiring_l1_sum": effective_wiring,
                "final_by_task": final_by_task, "history": hist,
                "cpu_seconds": cpu, "wall_seconds": wall, "checkpoint": f"checkpoints/{rid}.npz",
                "checkpoint_sha256": raw_hash(ck), "generated_utc": datetime.now(timezone.utc).isoformat(),
            }
            (ARCHIVE / "records" / f"{rid}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            records.append(rec)
            print(f"[{len(records)}/{total}] {rid} pass={final_by_task['taskA']['test_pass']}/{final_by_task['taskB']['test_pass']} means={final_by_task['taskA']['test_mean']:.3e}/{final_by_task['taskB']['test_mean']:.3e} params={params_count} cpu={cpu:.2f}s", flush=True)

    fields = ["run_id", "group", "rank", "seed", "task", "final_test_mean", "final_val_pass", "final_test_pass", "params", "physical_wiring_l1_sum", "effective_task_wiring_l1_sum", "cpu_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            if r["task"] is None:
                row = {k: r.get(k, "") for k in fields}
                row["final_test_mean"] = 0.5 * (r["final_by_task"]["taskA"]["test_mean"] + r["final_by_task"]["taskB"]["test_mean"])
                row["final_val_pass"] = bool(r["final_by_task"]["taskA"]["val_pass"] and r["final_by_task"]["taskB"]["val_pass"])
                row["final_test_pass"] = bool(r["final_by_task"]["taskA"]["test_pass"] and r["final_by_task"]["taskB"]["test_pass"])
            else:
                row = {k: r.get(k, "") for k in fields}
            wr.writerow(row)

    rec_by_key = {(r["group"], int(r["seed"])): r for r in records}
    per_seed = {}
    for s in cfg["model_seeds"]:
        seed = int(s)
        A = rec_by_key[("DEDICATED_A", seed)]
        B = rec_by_key[("DEDICATED_B", seed)]
        ded_avg = 0.5 * (A["final_test_mean"] + B["final_test_mean"])
        ded_wire = float(A["physical_wiring_l1_sum"] + B["physical_wiring_l1_sum"])
        ded_params = int(A["params"] + B["params"])
        entry = {
            "dedicated_A_test_mean": A["final_test_mean"], "dedicated_B_test_mean": B["final_test_mean"],
            "dedicated_avg": ded_avg, "dedicated_total_params": ded_params,
            "dedicated_total_wiring_abs": ded_wire,
            "dedicated_task_pass_count": int(A["final_test_pass"]) + int(B["final_test_pass"]),
        }
        for group in cfg["groups"]:
            if group in ("DEDICATED_A", "DEDICATED_B"):
                continue
            S = rec_by_key[(group, seed)]
            sh_a, sh_b = S["final_by_task"]["taskA"]["test_mean"], S["final_by_task"]["taskB"]["test_mean"]
            sh_avg = 0.5 * (sh_a + sh_b)
            entry[group] = {
                "A_test_mean": sh_a, "B_test_mean": sh_b, "avg_test_mean": sh_avg,
                "ratio_over_dedicated_avg": sh_avg / max(ded_avg, 1e-300),
                "params": int(S["params"]),
                "physical_wiring_l1_sum": float(S["physical_wiring_l1_sum"]),
                "effective_task_wiring_l1_sum": float(S["effective_task_wiring_l1_sum"]),
                "both_test_pass": bool(S["final_by_task"]["taskA"]["test_pass"] and S["final_by_task"]["taskB"]["test_pass"]),
                "task_pass_count": int(S["final_by_task"]["taskA"]["test_pass"]) + int(S["final_by_task"]["taskB"]["test_pass"]),
            }
        per_seed[str(seed)] = entry

    ded_pass = sum(per_seed[str(int(s))]["dedicated_task_pass_count"] for s in cfg["model_seeds"])
    ded_params = int(per_seed[str(int(cfg["model_seeds"][0]))]["dedicated_total_params"])
    ded_wire_med = float(statistics.median([per_seed[str(int(s))]["dedicated_total_wiring_abs"] for s in cfg["model_seeds"]]))
    summary = {}
    for group in cfg["groups"]:
        if group in ("DEDICATED_A", "DEDICATED_B"):
            continue
        ratios = [per_seed[str(int(s))][group]["ratio_over_dedicated_avg"] for s in cfg["model_seeds"]]
        pass_count = sum(per_seed[str(int(s))][group]["task_pass_count"] for s in cfg["model_seeds"])
        params = int(per_seed[str(int(cfg["model_seeds"][0]))][group]["params"])
        wire_med = float(statistics.median([per_seed[str(int(s))][group]["physical_wiring_l1_sum"] for s in cfg["model_seeds"]]))
        eff_wire_med = float(statistics.median([per_seed[str(int(s))][group]["effective_task_wiring_l1_sum"] for s in cfg["model_seeds"]]))
        quality = bool(pass_count >= ded_pass and float(statistics.median(ratios)) <= float(cfg["quality_ratio_threshold"]))
        resource = bool(params <= (1.0 - float(cfg["resource_reduction_fraction"])) * ded_params and wire_med <= (1.0 - float(cfg["resource_reduction_fraction"])) * ded_wire_med)
        summary[group] = {
            "task_pass_count": int(pass_count), "median_ratio_over_dedicated_avg": float(statistics.median(ratios)),
            "ratio_values": [float(v) for v in ratios], "params": params,
            "median_physical_wiring_l1_sum": wire_med, "median_effective_task_wiring_l1_sum": eff_wire_med,
            "quality_non_inferior": quality, "resource_reduction": resource, "group_supported": bool(quality and resource),
        }
    primary = "H06_PARTIAL_SHARING_SUPPORTED" if summary["PARTIAL_R2"]["group_supported"] else "H06_PARTIAL_SHARING_NOT_SUPPORTED"
    verdicts = {"primary": primary}
    for group in ("PARTIAL_R1", "PARTIAL_R2", "PARTIAL_R4", "FULL_SHARED"):
        verdicts[group] = ("H06_" + group + "_SHARING_SUPPORTED") if summary[group]["group_supported"] else ("H06_" + group + "_SHARING_NOT_SUPPORTED")
    analysis = {
        "study": "ARC-AOS", "version": VERSION,
        "kind": "new_preregistered_partial_sharing_intervention",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
        "new_learning_attempts": 18, "prior_learning_attempts": 1901,
        "cumulative_learning_attempts": 1919, "global_learning_run_cap": 2000,
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "per_seed": per_seed, "summary": summary,
        "baseline": {"dedicated_task_pass_count": int(ded_pass), "dedicated_total_params": ded_params, "dedicated_total_wiring_abs_median": ded_wire_med},
        "verdicts": verdicts,
        "limits": "One width14 K1 A2, two synthetic composite tasks sharing a quadratic basis, 3 fresh seeds, 5000 updates, task-channel input, CPU only; physical param/wiring reduction via shared core plus low-rank corrections; not build/transport/movement economics, contention, arbitrary task families or biological validation; broad H06/R05/final targets NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdicts": verdicts, "baseline": analysis["baseline"], "summary": summary}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
