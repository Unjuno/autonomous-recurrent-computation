"""Independent verifier for h15_looped_tf_pilot_v1."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1"); os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import torch  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from src.h15_looped_transformer_model import LoopedTransformer  # noqa: E402
from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

OUT = ROOT / "experiments" / "h15_looped_tf_pilot_v1"
CONFIG_PATH = ROOT / "configs" / "h15_looped_tf_pilot_v1.json"
MANIFEST_PATH = OUT / "h15_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h15_looped_tf_v1"))


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64); x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def nmse(pred, target, invvar, active):
    cols = list(range(pred.shape[1])) if pred.shape[1] == len(active) else list(active)
    r = pred[:, cols] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []
    def check(name, ok, detail): checks.append({"name": name, "pass": bool(ok), "detail": detail})

    bad = [rel for rel, info in manifest["text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds = ARCHIVE / manifest["dataset"]["path"]; ds_ok = ds.is_file() and raw_hash(ds) == manifest["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(manifest['text_files'])} bad={bad} dataset_ok={ds_ok}")

    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    arch_bad = [r["relative_path"] for r in arch if not (ARCHIVE / r["relative_path"]).is_file()
                or str((ARCHIVE / r["relative_path"]).stat().st_size) != r["bytes"]
                or raw_hash(ARCHIVE / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(arch_bad) == 0 and len(arch) >= 13,
          f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={arch_bad[:5]}")

    width, horizon, gate = int(config["width"]), int(config["horizon"]), float(config["gate"])
    active = tuple(int(v) for v in config["active_times"])
    data = dict(np.load(ds, allow_pickle=False))
    x = {s: embed(data[f"raw_{s}"], width) for s in ("train", "validation", "test")}
    y = {s: data[f"polynomial_{s}"] for s in ("train", "validation", "test")}
    inv = 1.0 / y["train"].var(axis=0, ddof=0)
    expected = {f"H15_{m}_s{s}" for m in ("ARC_A2_K1", "LOOPED_TF") for s in config["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}; grid_bad = [] if seen == expected and len(runs) == 6 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]; rp = ARCHIVE / "records" / f"{rid}.json"
        if not rp.is_file(): grid_bad.append([rid, "missing_record"]); continue
        rec = json.loads(rp.read_text(encoding="utf-8")); recs[rid] = rec
        if rec.get("status") != "ok": grid_bad.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            grid_bad.append([rid, "record_mismatch"])
    check("run_grid_and_records", len(grid_bad) == 0, f"runs={len(runs)} bad={grid_bad[:5]}")

    qual_bad = []; maxd = 0.0
    for rid, rec in recs.items():
        ck = ARCHIVE / rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]: qual_bad.append([rid, "hash"]); continue
        if rec["model"] == "ARC_A2_K1":
            d = np.load(ck, allow_pickle=False); w, c = np.asarray(d["w"]), np.asarray(d["c"])
            pv = kernel_forward(x["validation"], w, c, horizon, "A2"); pt = kernel_forward(x["test"], w, c, horizon, "A2")
            params = int(w.size + c.size)
            mac = horizon * width * width
        else:
            torch.manual_seed(0)
            net = LoopedTransformer(width, int(config["tf_d_model"]), int(config["tf_mlp"]), horizon)
            net.load_state_dict(torch.load(ck, map_location="cpu")); net.eval()
            with torch.no_grad():
                pv = net(torch.tensor(x["validation"], dtype=torch.float32)).numpy().astype(np.float64)
                pt = net(torch.tensor(x["test"], dtype=torch.float32)).numpy().astype(np.float64)
            params = int(sum(p.numel() for p in net.parameters()))
            mac = int(rec["analytic_mac_per_example"])
        vv = nmse(pv, y["validation"], inv, active); vt = nmse(pt, y["test"], inv, active)
        diffs = [float(np.max(np.abs(vv - np.array(rec["final_val_nmse"])))), float(np.max(np.abs(vt - np.array(rec["final_test_nmse"]))))]
        maxd = max(maxd, max(diffs))
        if max(diffs) > 1e-8 or bool(np.all(vv <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(vt <= gate)) != bool(rec["final_test_pass"]):
            qual_bad.append([rid, diffs])
        if int(rec["params"]) != params or int(rec["analytic_mac_per_example"]) != mac:
            qual_bad.append([rid, "params_or_mac"])
    check("checkpoint_quality_replay", len(qual_bad) == 0 and maxd <= 1e-8, f"max_abs_diff={maxd:.3e} bad={qual_bad[:5]}")

    arc = [recs[r["run_id"]] for r in runs if r["model"] == "ARC_A2_K1"]
    tf = [recs[r["run_id"]] for r in runs if r["model"] == "LOOPED_TF"]
    ap = int(sum(r["final_test_pass"] for r in arc)); tp = int(sum(r["final_test_pass"] for r in tf))
    am = float(statistics.median([r["final_test_mean"] for r in arc])); tm = float(statistics.median([r["final_test_mean"] for r in tf]))
    apar, tpar = int(arc[0]["params"]), int(tf[0]["params"])
    sup = bool(ap >= tp and am <= tm and apar <= tpar)
    verdict = "H15_PILOT_ARC_PARAM_EFFICIENT_SUPPORTED" if sup else "H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED"
    ab = []
    if analysis["verdict"] != verdict: ab.append("verdict")
    if (ap != analysis["models"]["ARC_A2_K1"]["final_test_pass_count"] or tp != analysis["models"]["LOOPED_TF"]["final_test_pass_count"]
            or abs(am - analysis["models"]["ARC_A2_K1"]["median_final_test_mean"]) > 1e-12
            or abs(tm - analysis["models"]["LOOPED_TF"]["median_final_test_mean"]) > 1e-12
            or apar != analysis["models"]["ARC_A2_K1"]["params"] or tpar != analysis["models"]["LOOPED_TF"]["params"]
            or analysis["new_learning_attempts"] != 6 or analysis["prior_learning_attempts"] != 1337
            or analysis["cumulative_learning_attempts"] != 1343 or analysis["global_learning_run_cap"] != 2000):
        ab.append("metrics_or_ledger")
    check("analysis_verdict_and_ledger_recomputed", len(ab) == 0,
          f"verdict={verdict} arc_pass={ap} tf_pass={tp} arc_med={am:.6f} tf_med={tm:.6f} arc_params={apar} tf_params={tpar} bad={ab}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    report = {"study": "ARC-AOS", "version": "h15_looped_tf_pilot_v1", "kind": "independent_verification",
              "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
              "checks_total": len(checks), "checks": checks, "verdict": verdict, "new_learning_attempts": 6}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
