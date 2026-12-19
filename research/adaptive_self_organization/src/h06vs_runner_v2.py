"""H06/R05/R12 activation x learning-rate tuning on the 2:1 replay protocol v1 runner (GPU-enabled)."""
from __future__ import annotations
import csv, hashlib, json, math, os, statistics, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h06_act_model import CoupledActivationARC  # noqa: E402
EXP_OUT = ROOT / "experiments" / "h06_vs_transformer_v1"
CONFIG_PATH = ROOT / "configs" / "h06_vs_transformer_v1.json"
MANIFEST_PATH = EXP_OUT / "h06vs_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h06_vs_transformer_v1"))
DATASET_PATH = ARCHIVE / "data" / "h06vs_dataset.npz"
VERSION = "h06_vs_transformer_v1"
TASKS = ("taskA", "taskB", "taskC")


def raw_hash(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p):
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width, tid):
    x = np.zeros((len(raw), width))
    x[:, 0] = 0.5 * raw[:, 0]
    x[:, 1] = 0.5 * raw[:, 1]
    x[:, 2 + tid] = 0.5
    return x


def nmse_np(pred, target, inv):
    return np.mean((pred - target) ** 2, axis=0) * inv


def arm_cfg(arm, cfg):
    return ("gelu" if arm == "ARC_GELU56" else "tf"), float(cfg.get("learning_rate_by_arm", {}).get(arm, 0.003))


def run_episode(cfg, arrays, arm, init_seed, rng_seed):
    width, horizon = int(cfg["width"]), int(cfg["horizon"])
    blocks, upb = int(cfg["blocks_per_stage"]), int(cfg["updates_per_block"])
    stage_upd = int(cfg["stage_updates"])
    batch, clip = int(cfg["batch"]), float(cfg["clip"])
    activation, lr = arm_cfg(arm, cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and bool(cfg.get("use_gpu", True)) else "cpu")
    if device.type == "cuda":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(int(init_seed))
    if arm == "TF2L_D16":
        from src.h15_tf2_model import Transformer2LBaseline
        model = Transformer2LBaseline(int(cfg["tf_d_model"]), int(cfg["tf_nhead"]), int(cfg["tf_ff"]), horizon, int(cfg["tf_nlayers"])).to(device)
    else:
        model = CoupledActivationARC(width, horizon, int(init_seed), activation, tuple(int(v) for v in cfg["read_steps"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(int(rng_seed))
    inv_t = {t: torch.tensor(arrays["inv"][t], dtype=torch.float32, device=device) for t in TASKS}
    x_tr = {t: torch.tensor(arrays["x_train_" + t], dtype=torch.float32, device=device) for t in TASKS}
    y_tr = {t: torch.tensor(arrays["y_" + t + "_train"], dtype=torch.float32, device=device) for t in TASKS}

    raw_tr_t = torch.tensor(arrays["raw_train"], dtype=torch.float32, device=device)

    def model_input(task, idx_t):
        return raw_tr_t[idx_t] if arm == "TF2L_D16" else x_tr[task][idx_t]

    def train_batch(task):
        idx = rng.integers(0, len(x_tr[task]), batch)
        idx_t = torch.from_numpy(idx).to(device)
        opt.zero_grad()
        pred = model(model_input(task, idx_t))
        loss = (((pred - y_tr[task][idx_t]) ** 2) * inv_t[task]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        return float(loss.item())

    def eval_split(split, task):
        model.eval()
        with torch.no_grad():
            xb = torch.tensor(arrays[f"raw_{split}"], dtype=torch.float32, device=device) if arm == "TF2L_D16" else torch.tensor(arrays[f"x_{split}_{task}"], dtype=torch.float32, device=device)
            pred = model(xb).cpu().numpy().astype(np.float64)
        model.train()
        return nmse_np(pred, arrays[f"y_{task}_{split}"], arrays["inv"][task])

    for _ in range(stage_upd):
        train_batch("taskA")
    trace = []
    replay_counts = []
    for phase in (2, 3):
        current = TASKS[phase - 1]
        old_tasks = TASKS[:phase - 1]
        for block in range(blocks):
            r = int(cfg["ratio_vectors"]["RATIO_2_1"][0]) if phase == 2 else int(sum(cfg["ratio_vectors"]["RATIO_2_1"]))
            replay_counts.append(r)
            for _ in range(upb):
                train_batch(current)
                for i in range(r):
                    train_batch(old_tasks[0] if i < int(cfg["ratio_vectors"]["RATIO_2_1"][0]) else old_tasks[1])
            probe = []
            for task in TASKS:
                nm = eval_split("probe", task)
                probe.append(float(np.mean(nm)))
            trace.append({"phase": phase, "block": block + 1, "qA": probe[0], "qB": probe[1], "qC": probe[2], "replay": r})
    ck = ARCHIVE / "checkpoints" / f"H06VS_{arm}_s{init_seed}.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ck)
    return {"model": model, "checkpoint": ck, "trace": trace, "replay_counts": replay_counts, "device": str(device)}


def run_one(task):
    arm, seed = task
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    arrays = {}
    width = int(cfg["width"])
    for task_name, tid in (("taskA", 0), ("taskB", 1), ("taskC", 2)):
        for split in ("train", "probe", "validation", "test"):
            arrays[f"y_{task_name}_{split}"] = data[f"{task_name}_{split}"]
            arrays[f"x_{split}_{task_name}"] = embed(data[f"raw_{split}"], width, tid)
    arrays["inv"] = {t: 1.0 / arrays[f"y_{t}_train"].var(axis=0, ddof=0) for t in TASKS}
    for _split in ("train", "probe", "validation", "test"):
        arrays[f"raw_{_split}"] = data[f"raw_{_split}"]
    rid = f"H06VS_{arm}_s{seed}"
    wall0, cpu0 = time.perf_counter(), time.process_time()
    roll = run_episode(cfg, arrays, arm, seed, seed + 900000)
    model = roll["model"]
    device = torch.device(roll["device"])
    final_by_task = {}
    for task_name in TASKS:
        for split in ("validation", "test"):
            model.eval()
            with torch.no_grad():
                xb = torch.tensor(arrays[f"raw_{split}"], dtype=torch.float32, device=device) if arm == "TF2L_D16" else torch.tensor(arrays[f"x_{split}_{task_name}"], dtype=torch.float32, device=device)
                pred = model(xb).cpu().numpy().astype(np.float64)
            model.train()
            nm = nmse_np(pred, arrays[f"y_{task_name}_{split}"], arrays["inv"][task_name])
            tag = "val" if split == "validation" else "test"
            final_by_task.setdefault(task_name, {})
            final_by_task[task_name][f"{tag}_nmse"] = [float(v) for v in nm]
            final_by_task[task_name][f"{tag}_mean"] = float(np.mean(nm))
            final_by_task[task_name][f"{tag}_pass"] = bool(np.all(nm <= float(cfg["gate"])))
    combined = float(np.mean([final_by_task[t]["test_mean"] for t in TASKS]))
    all3 = bool(all(final_by_task[t]["test_pass"] for t in TASKS))
    cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
    activation, lr = arm_cfg(arm, cfg)
    return {
        "run_id": rid, "version": VERSION, "arm": arm, "seed": int(seed), "status": "ok",
        "activation": activation, "learning_rate": lr, "width": width, "horizon": int(cfg["horizon"]),
        "device": roll["device"], "params": int(sum(p.numel() for p in model.parameters())),
        "final_by_task": final_by_task, "final_combined_test_mean": combined, "all_three_test_pass": all3,
        "task_test_pass_count": int(sum(final_by_task[t]["test_pass"] for t in TASKS)),
        "replay_counts": [int(x) for x in roll["replay_counts"]], "eval_probe_trace": roll["trace"],
        "cpu_seconds": cpu, "wall_seconds": wall,
        "checkpoint": f"checkpoints/{roll['checkpoint'].name}", "checkpoint_sha256": raw_hash(roll["checkpoint"]),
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
            print(f"[{len(results)}/{len(tasks)}] {rec['run_id']} act={rec['activation']} lr={rec['learning_rate']} passABC={''.join('1' if rec['final_by_task'][t]['test_pass'] else '0' for t in TASKS)} combined={rec['final_combined_test_mean']:.4e} dev={rec['device']} cpu={rec['cpu_seconds']:.1f}s", flush=True)
    records = [results[f"H06VS_{arm}_s{int(seed)}"] for arm, seed in tasks]
    for rec in records:
        (ARCHIVE / "records" / f"{rec['run_id']}.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    fields = ["run_id", "arm", "seed", "activation", "learning_rate", "device", "task_test_pass_count", "all_three_test_pass", "A_val_mean", "A_test_mean", "B_val_mean", "B_test_mean", "C_val_mean", "C_test_mean", "combined_test_mean", "params", "cpu_seconds", "wall_seconds", "checkpoint", "checkpoint_sha256"]
    with (EXP_OUT / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            fb = r["final_by_task"]
            wr.writerow({"run_id": r["run_id"], "arm": r["arm"], "seed": r["seed"], "activation": r["activation"], "learning_rate": r["learning_rate"], "device": r["device"], "task_test_pass_count": r["task_test_pass_count"], "all_three_test_pass": r["all_three_test_pass"], "A_val_mean": fb["taskA"]["val_mean"], "A_test_mean": fb["taskA"]["test_mean"], "B_val_mean": fb["taskB"]["val_mean"], "B_test_mean": fb["taskB"]["test_mean"], "C_val_mean": fb["taskC"]["val_mean"], "C_test_mean": fb["taskC"]["test_mean"], "combined_test_mean": r["final_combined_test_mean"], "params": r["params"], "cpu_seconds": r["cpu_seconds"], "wall_seconds": r["wall_seconds"], "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"]})
    summary = {}
    for arm in cfg["arms"]:
        rs = [r for r in records if r["arm"] == arm]
        def med(fn):
            return float(statistics.median([fn(r) for r in rs]))
        summary[arm] = {
            "n": len(rs), "activation": rs[0]["activation"], "learning_rate": rs[0]["learning_rate"], "device": rs[0]["device"],
            "A_test_pass_count": int(sum(r["final_by_task"]["taskA"]["test_pass"] for r in rs)),
            "B_test_pass_count": int(sum(r["final_by_task"]["taskB"]["test_pass"] for r in rs)),
            "C_test_pass_count": int(sum(r["final_by_task"]["taskC"]["test_pass"] for r in rs)),
            "all_three_pass_count": int(sum(r["all_three_test_pass"] for r in rs)),
            "median_A_test_mean": med(lambda r: r["final_by_task"]["taskA"]["test_mean"]),
            "median_B_test_mean": med(lambda r: r["final_by_task"]["taskB"]["test_mean"]),
            "median_C_test_mean": med(lambda r: r["final_by_task"]["taskC"]["test_mean"]),
            "median_combined_test_mean": med(lambda r: r["final_combined_test_mean"]),
            "params": int(rs[0]["params"]), "median_cpu_seconds": med(lambda r: r["cpu_seconds"]), "median_wall_seconds": med(lambda r: r["wall_seconds"]),
        }
    ref = summary["PHI_LR001"]
    passing = [a for a in cfg["arms"] if summary[a]["all_three_pass_count"] >= ref["all_three_pass_count"]]
    best = min(passing, key=lambda a: summary[a]["median_combined_test_mean"]) if passing else "PHI_LR001"
    tuning_improves = bool(best != "PHI_LR001" and summary[best]["median_combined_test_mean"] < ref["median_combined_test_mean"])
    criteria = {"reference": "PHI_LR001", "reference_combined": ref["median_combined_test_mean"], "best_arm": best, "best_combined": summary[best]["median_combined_test_mean"], "tuning_improves": tuning_improves}
    verdicts = {"overall": "H06_ACTIVATION_TUNING_V1_SUPPORTED" if tuning_improves else "H06_ACTIVATION_TUNING_V1_NOT_SUPPORTED"}
    device_name = records[0]["device"]
    analysis = {
        "study": "ARC-AOS", "version": VERSION, "kind": "new_preregistered_activation_tuning_gpu",
        "generated_utc": datetime.now(timezone.utc).isoformat(), "config": cfg, "device": device_name,
        "new_learning_attempts": 6, "prior_learning_attempts": 3391,
        "cumulative_learning_attempts": 3397, "learning_budget_authorization": cfg["learning_budget_authorization"],
        "counts": {"runs": len(records), "status_ok": sum(1 for r in records if r["status"] == "ok")},
        "summary": summary, "criteria": criteria, "verdicts": verdicts,
        "limits": "Synthetic three-task quadratic proxy, width56, 6 arms x 3 seeds, 6,000 updates per run, GPU authorized; activation variants replace only the nonlinearity; replay-based verifier with deterministic settings; single width; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.",
    }
    (EXP_OUT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"criteria": criteria, "verdicts": verdicts, "summary_combined": {a: summary[a]["median_combined_test_mean"] for a in cfg["arms"]}}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
