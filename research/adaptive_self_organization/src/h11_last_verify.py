"""Independent verifier for h11_last_token_v1."""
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
from src.h11_token_parity_model_v2 import TokenParityRNN  # noqa: E402

OUT = ROOT / "experiments" / "h11_last_token_v1"
CONFIG_PATH = ROOT / "configs" / "h11_last_token_v1.json"
MANIFEST_PATH = OUT / "h11_last_manifest.json"
ARCHIVE = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_last_token_v1"))


def raw_hash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()


def text_hash(p: Path) -> str: return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def metrics(logits, target):
    return float(np.mean((logits >= 0) == (target > 0))), float(np.mean((logits - target) ** 2))


def main() -> int:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "analysis.json").read_text(encoding="utf-8"))
    runs = list(csv.DictReader((OUT / "runs.csv").open(encoding="utf-8", newline="")))
    checks = []
    def check(n, ok, d): checks.append({"name": n, "pass": bool(ok), "detail": d})
    bad = [rel for rel, info in manifest["text_files"].items() if not (REPO / rel).is_file() or text_hash(REPO / rel) != info["sha256"]]
    ds = ARCHIVE / manifest["dataset"]["path"]; ds_ok = ds.is_file() and raw_hash(ds) == manifest["dataset"]["sha256_raw"]
    check("pre_run_manifest_and_dataset_hashes", len(bad) == 0 and ds_ok, f"text_files={len(manifest['text_files'])} bad={bad} dataset_ok={ds_ok}")
    arch = list(csv.DictReader((OUT / "archive_manifest.csv").open(encoding="utf-8", newline="")))
    ab = [r["relative_path"] for r in arch if not (ARCHIVE / r["relative_path"]).is_file() or str((ARCHIVE / r["relative_path"]).stat().st_size) != r["bytes"] or raw_hash(ARCHIVE / r["relative_path"]) != r["sha256"]]
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 7, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    data = dict(np.load(ds, allow_pickle=False)); expected = {f"H11LT_s{s}" for s in config["model_seeds"]}; seen = {r["run_id"] for r in runs}; recs = {}; gb = [] if seen == expected and len(runs) == 3 else [["grid", len(runs)]]
    for row in runs:
        rid = row["run_id"]; rp = ARCHIVE / "records" / f"{rid}.json"
        if not rp.is_file(): gb.append([rid, "missing_record"]); continue
        rec = json.loads(rp.read_text(encoding="utf-8")); recs[rid] = rec
        if rec.get("status") != "ok": gb.append([rid, "status"])
        if rec.get("checkpoint") != row["checkpoint"] or rec.get("checkpoint_sha256") != row["checkpoint_sha256"]: gb.append([rid, "mismatch"])
    check("run_grid_and_records", len(gb) == 0, f"runs={len(runs)} bad={gb[:5]}")
    qb = []; maxd = 0.0
    for rid, rec in recs.items():
        ck = ARCHIVE / rec["checkpoint"]
        if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]: qb.append([rid, "hash"]); continue
        torch.manual_seed(0); net = TokenParityRNN(int(config["width"])); net.load_state_dict(torch.load(ck, map_location="cpu")); net.eval()
        with torch.no_grad():
            pv = net(torch.tensor(data["val_tokens"], dtype=torch.long)).numpy()
        va, vm = metrics(pv, data["val_target"]); d0 = max(abs(va - rec["final_val_acc"]), abs(vm - rec["final_val_mse"])); maxd = max(maxd, d0)
        if d0 > 1e-10: qb.append([rid, "val", d0])
        for L in config["test_lengths"]:
            x = torch.tensor(data[f"test_tokens_{L}"], dtype=torch.long)
            with torch.no_grad(): p = net(x).numpy()
            acc, mse = metrics(p, data[f"test_target_{L}"])
            d = max(abs(acc - rec["final_test"][str(L)]["acc"]), abs(mse - rec["final_test"][str(L)]["mse"])); maxd = max(maxd, d)
            if d > 1e-10: qb.append([rid, L, d])
        if int(rec["params"]) != 224: qb.append([rid, "params"])
    check("checkpoint_quality_replay_all_lengths", len(qb) == 0 and maxd <= 1e-10, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    learned = all(rec["final_val_acc"] >= 0.90 for rec in recs.values())
    med = {str(L): float(statistics.median([r["final_test"][str(L)]["acc"] for r in recs.values()])) for L in config["test_lengths"]}
    if learned:
        verdict = "H11_LAST_TOKEN_LENGTH_GENERALIZATION_SUPPORTED" if (med["32"] >= 0.80 and med["64"] >= 0.70 and med["128"] >= 0.65) else "H11_LAST_TOKEN_LENGTH_GENERALIZATION_NOT_SUPPORTED"
    else: verdict = "H11_LAST_TOKEN_NOT_LEARNED"
    vbad = []
    if analysis["verdict"] != verdict or bool(analysis["learned"]) != learned: vbad.append("verdict")
    for L in config["test_lengths"]:
        if abs(med[str(L)] - analysis["median_test_accuracy"][str(L)]) > 1e-12: vbad.append(f"acc_{L}")
    if analysis["new_learning_attempts"] != 3 or analysis["prior_learning_attempts"] != 1364 or analysis["cumulative_learning_attempts"] != 1367 or analysis["global_learning_run_cap"] != 2000: vbad.append("ledger")
    check("analysis_verdict_and_ledger_recomputed", len(vbad) == 0, f"verdict={verdict} learned={learned} median={med} bad={vbad[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    report = {"study": "ARC-AOS", "version": "h11_last_token_v1", "kind": "independent_verification",
              "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks), "checks_total": len(checks),
              "checks": checks, "verdict": verdict, "new_learning_attempts": 3}
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
