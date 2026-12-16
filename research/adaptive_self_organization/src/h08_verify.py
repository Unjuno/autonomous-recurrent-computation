"""Independent verifier for h08_h09_basis_composite_v1."""
from __future__ import annotations
import csv, hashlib, json, os, statistics, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_kernel_v1 import forward as kernel_forward  # noqa: E402

OUT = ROOT / "experiments" / "h08_h09_basis_composite_v1"
CONFIG_PATH = ROOT / "configs" / "h08_basis_composite_v1.json"
MANIFEST_PATH = OUT / "h08_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h08_h09_v1"))


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def embed(raw, width):
    x = np.zeros((len(raw), width), dtype=np.float64)
    x[:, 0] = 0.5 * raw[:, 0]; x[:, 1] = 0.5 * raw[:, 1]
    return x


def nmse(pred, target, invvar, active):
    r = pred[:, list(active)] - target
    return np.mean(r * r, axis=0) * invvar


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []
    def check(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    bad = [rel for rel, info in manifest["text_files"].items()
           if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds = ARCHIVE / manifest["dataset"]["path"]
    ds_ok = ds.is_file() and raw_hash(ds) == manifest["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok,
          f"text_files={len(manifest['text_files'])} bad={bad} dataset_ok={ds_ok}")

    arch_rows = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    arch_bad = [r["relative_path"] for r in arch_rows
                if not (ARCHIVE / r["relative_path"]).is_file()
                or str((ARCHIVE / r["relative_path"]).stat().st_size) != r["bytes"]
                or raw_hash(ARCHIVE / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(arch_bad) == 0 and len(arch_rows) >= 19,
          f"files={len(arch_rows)} bytes={sum(int(r['bytes']) for r in arch_rows)} bad={arch_bad[:5]}")

    width, horizon, gate = int(config["width"]), int(config["horizon"]), float(config["gate"])
    active = tuple(int(v) for v in config["active_times"])
    data = dict(np.load(ds, allow_pickle=False))
    x = {s: embed(data[f"raw_{s}"], width) for s in ("train", "validation", "test")}
    ya = {k: {s: data[f"{k}_{s}"] for s in ("train", "validation", "test")} for k in ("basis", "composite")}
    inv = {k: 1.0 / ya[k]["train"].var(axis=0, ddof=0) for k in ("basis", "composite")}
    expected = set()
    for seed in config["model_seeds"]:
        expected.update({f"H08_s{seed}_stageA_basis", f"H08_s{seed}_stageB_pretrain", f"H08_s{seed}_stageB_scratch"})
    seen = {r["run_id"] for r in runs}
    records = {}
    grid_bad = [] if seen == expected and len(runs) == 9 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]
        rp = ARCHIVE / "records" / f"{rid}.json"
        if not rp.is_file():
            grid_bad.append([rid, "missing_record"]); continue
        rec = json.loads(rp.read_text(encoding="utf-8")); records[rid] = rec
        if rec.get("status") != "ok":
            grid_bad.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]:
            grid_bad.append([rid, "record_mismatch"])
    check("run_grid_and_records", len(grid_bad) == 0, f"runs={len(runs)} bad={grid_bad[:5]}")

    badq = []
    maxd = 0.0
    for rid, rec in records.items():
        ckpt = ARCHIVE / rec["checkpoint"]
        if not ckpt.is_file() or raw_hash(ckpt) != rec["checkpoint_sha256"]:
            badq.append([rid, "hash"]); continue
        d = np.load(ckpt, allow_pickle=False)
        w, c = np.asarray(d["w"]), np.asarray(d["c"])
        kind = rec["kind"]
        v = nmse(kernel_forward(x["validation"], w, c, horizon, "A2"), ya[kind]["validation"], inv[kind], active)
        t = nmse(kernel_forward(x["test"], w, c, horizon, "A2"), ya[kind]["test"], inv[kind], active)
        diffs = [float(np.max(np.abs(v - np.array(rec["final_val_nmse"])))),
                 float(np.max(np.abs(t - np.array(rec["final_test_nmse"]))))]
        maxd = max(maxd, max(diffs))
        if max(diffs) > 1e-10 or bool(np.all(v <= gate)) != bool(rec["final_val_pass"]) or bool(np.all(t <= gate)) != bool(rec["final_test_pass"]):
            badq.append([rid, diffs])
        if rec.get("retention") is not None:
            rk = rec["retention"]["kind"]
            rt = nmse(kernel_forward(x["test"], w, c, horizon, "A2"), ya[rk]["test"], inv[rk], active)
            dd = float(np.max(np.abs(rt - np.array(rec["retention"]["test_nmse"]))))
            maxd = max(maxd, dd)
            if dd > 1e-10:
                badq.append([rid, "retention"])
        if rec.get("captured") is not None:
            if "w_3000" not in d or "c_3000" not in d:
                badq.append([rid, "snapshot_missing"]); continue
            tc = nmse(kernel_forward(x["test"], np.asarray(d["w_3000"]), np.asarray(d["c_3000"]), horizon, "A2"),
                      ya[kind]["test"], inv[kind], active)
            dd = float(np.max(np.abs(tc - np.array(rec["captured"]["test_nmse"]))))
            maxd = max(maxd, dd)
            if dd > 1e-10:
                badq.append([rid, "captured"])
    check("checkpoint_quality_and_retention_replay", len(badq) == 0 and maxd <= 1e-10,
          f"max_abs_diff={maxd:.3e} bad={badq[:5]}")

    A = {int(r["seed"]): r for r in records.values() if r["run_id"].endswith("stageA_basis")}
    P = {int(r["seed"]): r for r in records.values() if r["run_id"].endswith("stageB_pretrain")}
    S = {int(r["seed"]): r for r in records.values() if r["run_id"].endswith("stageB_scratch")}
    seeds = sorted(A)
    ratios = [P[s]["final_test_mean"] / max(S[s]["captured"]["test_mean"], 1e-300) for s in seeds]
    p_pass = int(sum(1 for s in seeds if P[s]["final_test_pass"]))
    s_pass = int(sum(1 for s in seeds if S[s]["captured"]["test_pass"]))
    med = float(statistics.median(ratios)); nless = int(sum(1 for r in ratios if r < 1.0))
    supported = bool(p_pass >= s_pass and med < 1.0 and nless >= 2)
    hv = "H09_BASIS_REUSE_SUPPORTED" if supported else "H09_BASIS_REUSE_NOT_SUPPORTED"
    ab = []
    if analysis["h09_verdict"] != hv or analysis["h08_verdict"] != "H08_AUTONOMOUS_BASIS_NOT_VERIFIED":
        ab.append("verdict")
    if (abs(med - analysis["paired_pretrain_over_scratch3000_mean_test_nmse"]["median"]) > 1e-12
            or p_pass != analysis["stage_b_pretrain"]["final_test_pass_count"]
            or s_pass != analysis["stage_b_scratch_at_3000"]["final_test_pass_count"]
            or analysis["new_learning_attempts"] != 9 or analysis["prior_learning_attempts"] != 1328
            or analysis["cumulative_learning_attempts"] != 1337 or analysis["global_learning_run_cap"] != 2000):
        ab.append("metrics_or_ledger")
    check("analysis_verdict_and_ledger_recomputed", len(ab) == 0,
          f"verdict={hv} p_pass={p_pass} s_pass={s_pass} ratio_median={med:.4f} n_less={nless} bad={ab}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")

    report = {"study": "ARC-AOS", "version": "h08_h09_basis_composite_v1",
              "kind": "independent_verification", "pass": all(c["pass"] for c in checks),
              "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
              "checks": checks, "h09_verdict": hv, "h08_verdict": "H08_AUTONOMOUS_BASIS_NOT_VERIFIED",
              "new_learning_attempts": 9}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
