"""Independent verifier for h11_relqa_anneal_cot_rl_v3 (full training replay, parallel)."""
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
import torch.nn.functional as F  # noqa: E402
torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.h11_cot_model import TwoHopCoTTransformer  # noqa: E402
OUT = ROOT / "experiments" / "h11_relqa_anneal_cot_rl_v3"
CFG = ROOT / "configs" / "h11_relqa_anneal_cot_rl_v3.json"
MAN = OUT / "h11act_manifest.json"
ARCH = Path(os.path.expanduser("~/ARC_Library/ARC_AOS_h11_relqa_anneal_cot_rl_v3"))
DATASET_PATH = ARCH / "data" / "h11act_dataset.npz"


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
    return TwoHopCoTTransformer(
        int(cfg["vocab"]), int(cfg["d_model"]), int(cfg["nhead"]), int(cfg["ff"]),
        int(cfg["nlayers"]), int(cfg["max_rel"]), 8,
    )


def eval_model(model, tokens_np, mid_np, target_np):
    model.eval()
    with torch.no_grad():
        th = torch.tensor(tokens_np, dtype=torch.long)
        ym = torch.tensor(mid_np, dtype=torch.long)
        yf = torch.tensor(target_np, dtype=torch.long)
        mid_logits = model.forward_last(th)[:, :4]
        mid_ce = float(F.cross_entropy(mid_logits, ym, reduction="mean").item())
        mid_pred = mid_logits.argmax(dim=1)
        mid_acc = float((mid_pred == ym).float().mean().item())
        aug = torch.cat([th, mid_pred.unsqueeze(1)], dim=1)
        final_logits = model.forward_last(aug)[:, 4:8]
        final_ce = float(F.cross_entropy(final_logits, yf, reduction="mean").item())
        final_acc = float((final_logits.argmax(dim=1) == yf).float().mean().item())
    model.train()
    return {"final_acc": final_acc, "final_ce": final_ce, "mid_acc": mid_acc, "mid_ce": mid_ce}


def verify_one(task):
    rid, rec = task
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    data = dict(np.load(DATASET_PATH, allow_pickle=False))
    arm = rec["training_algorithm"]
    seed = int(rec["seed"])
    bad = []
    maxd = 0.0
    ck = ARCH / rec["checkpoint"]
    if not ck.is_file() or raw_hash(ck) != rec["checkpoint_sha256"]:
        return {"rid": rid, "bad": [["checkpoint_hash"]], "maxd": maxd}
    model = create_model(cfg, seed)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    rng = np.random.default_rng(seed + 900000)
    upd, batch, clip, gate, ev = int(cfg["updates"]), int(cfg["batch"]), float(cfg["clip"]), float(cfg["gate"]), int(cfg["eval_interval"])
    hybrid_ce = int(cfg["hybrid_ce_updates"])
    anneal_max = float(cfg["anneal_max_weight"])
    rl_coef, ent_coef = float(cfg["rl_coef"]), float(cfg["entropy_coef"])
    baseline = float(cfg["baseline_init"])
    base_ema = float(cfg["baseline_ema"])
    train_tok, train_mid, train_tgt = data["train_tokens"], data["train_mid"], data["train_target"]
    val_tok, val_mid, val_tgt = data["val_tokens"], data["val_mid"], data["val_target"]
    hist = []
    vm = eval_model(model, val_tok, val_mid, val_tgt)
    hist.append({"update": 0, "val_final_acc": vm["final_acc"], "val_final_ce": vm["final_ce"], "val_mid_acc": vm["mid_acc"], "val_mid_ce": vm["mid_ce"]})
    for step in range(1, upd + 1):
        idx = rng.integers(0, len(train_tok), batch)
        xb = torch.tensor(train_tok[idx], dtype=torch.long)
        ym = torch.tensor(train_mid[idx], dtype=torch.long)
        yf = torch.tensor(train_tgt[idx], dtype=torch.long)
        opt.zero_grad()
        mode = arm
        if arm == "HYBRID_SWITCH":
            mode = "SUP_TEACHER" if step <= hybrid_ce else "RL_COT_PROCESS"
        if mode == "SUP_TEACHER":
            mid_logits = model.forward_last(xb)[:, :4]
            aug = torch.cat([xb, ym.unsqueeze(1)], dim=1)
            final_logits = model.forward_last(aug)[:, 4:8]
            loss = F.cross_entropy(mid_logits, ym, reduction="mean") + F.cross_entropy(final_logits, yf, reduction="mean")
        elif mode == "RL_COT_PROCESS":
            mid_logits = model.forward_last(xb)[:, :4]
            dist = torch.distributions.Categorical(logits=mid_logits)
            mid_sampled = dist.sample()
            logp = dist.log_prob(mid_sampled)
            entropy = dist.entropy().mean()
            aug = torch.cat([xb, mid_sampled.unsqueeze(1)], dim=1)
            final_logits = model.forward_last(aug)[:, 4:8]
            ce_final = F.cross_entropy(final_logits, yf, reduction="mean")
            with torch.no_grad():
                reward = 0.5 * ((mid_sampled == ym).float() + (final_logits.argmax(dim=1) == yf).float())
                adv = reward - baseline
                baseline = base_ema * baseline + (1.0 - base_ema) * float(reward.mean().item())
            loss = ce_final + rl_coef * (-(logp * adv).mean()) - ent_coef * entropy
        else:
            mid_logits = model.forward_last(xb)[:, :4]
            ce_mid = F.cross_entropy(mid_logits, ym, reduction="mean")
            dist = torch.distributions.Categorical(logits=mid_logits)
            mid_sampled = dist.sample()
            logp = dist.log_prob(mid_sampled)
            entropy = dist.entropy().mean()
            aug_s = torch.cat([xb, mid_sampled.unsqueeze(1)], dim=1)
            final_s = model.forward_last(aug_s)[:, 4:8]
            ce_s = F.cross_entropy(final_s, yf, reduction="mean")
            aug_t = torch.cat([xb, ym.unsqueeze(1)], dim=1)
            final_t = model.forward_last(aug_t)[:, 4:8]
            ce_t = F.cross_entropy(final_t, yf, reduction="mean")
            w = anneal_max * step / float(upd)
            if arm == "ANNEAL_MIX_RL":
                with torch.no_grad():
                    reward = 0.5 * ((mid_sampled == ym).float() + (final_s.argmax(dim=1) == yf).float())
                    adv = reward - baseline
                    baseline = base_ema * baseline + (1.0 - base_ema) * float(reward.mean().item())
                loss = ce_mid + (1.0 - w) * ce_t + w * ce_s + w * rl_coef * (-(logp * adv).mean()) - ent_coef * entropy
            else:
                loss = ce_mid + (1.0 - w) * ce_t + w * ce_s
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if step % ev == 0:
            vm = eval_model(model, val_tok, val_mid, val_tgt)
            hist.append({"update": step, "val_final_acc": vm["final_acc"], "val_final_ce": vm["final_ce"], "val_mid_acc": vm["mid_acc"], "val_mid_ce": vm["mid_ce"]})
    fv = eval_model(model, val_tok, val_mid, val_tgt)
    test = {str(k): eval_model(model, data[f"test_tokens_{k}"], data[f"test_mid_{k}"], data[f"test_target_{k}"]) for k in cfg["test_ks"]}
    for key, val in (("final_val_final_acc", fv["final_acc"]), ("final_val_final_ce", fv["final_ce"]), ("final_val_mid_acc", fv["mid_acc"]), ("final_val_mid_ce", fv["mid_ce"])):
        d = abs(val - rec[key]); maxd = max(maxd, d)
        if d > 1e-5:
            bad.append([key, d])
    if bool(fv["final_acc"] >= gate) != bool(rec["final_val_pass"]) or bool(fv["mid_acc"] >= gate) != bool(rec["mid_val_pass"]):
        bad.append(["val_pass_flags"])
    for k in cfg["test_ks"]:
        ks = str(k)
        for field in ("final_acc", "final_ce", "mid_acc", "mid_ce"):
            d = abs(test[ks][field] - float(rec["final_test"][ks][field])); maxd = max(maxd, d)
            if d > 1e-5:
                bad.append(["test", ks, field, d])
    rec_hist = rec.get("history") or []
    if len(rec_hist) != len(hist):
        bad.append(["history_len", len(rec_hist), len(hist)])
    else:
        for h1, h2 in zip(hist, rec_hist):
            if int(h1["update"]) != int(h2["update"]):
                bad.append(["history_update", h1["update"]])
                break
            for f in ("val_final_acc", "val_final_ce", "val_mid_acc", "val_mid_ce"):
                d = abs(h1[f] - float(h2[f])); maxd = max(maxd, d)
                if d > 1e-5:
                    bad.append(["history", h1["update"], f, d])
                    break
    saved = torch.load(ck, map_location="cpu")
    sd = model.state_dict()
    ck_diff = max(float(torch.max(torch.abs(saved[k] - sd[k])).item()) for k in saved)
    maxd = max(maxd, ck_diff)
    if ck_diff > 1e-5:
        bad.append(["checkpoint_state", ck_diff])
    params = int(sum(p.numel() for p in model.parameters()))
    if params != int(rec["params"]):
        bad.append(["params", params, rec["params"]])
    if int(rec["updates"]) != upd:
        bad.append(["updates"])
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
    check("archive_manifest_full_hash", len(ab) == 0 and len(arch) >= 25, f"files={len(arch)} bytes={sum(int(r['bytes']) for r in arch)} bad={ab[:5]}")
    expected = {f"H11ACT_{a}_s{s}" for a in cfg["arms"] for s in cfg["model_seeds"]}
    seen = {r["run_id"] for r in runs}
    recs = {}
    gb = [] if seen == expected and len(runs) == 12 else [["grid", len(runs)]]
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
    check("full_training_checkpoint_history_and_metrics_replay", len(qb) == 0 and maxd <= 1e-5, f"max_abs_diff={maxd:.3e} bad={qb[:5]}")
    summary = {}
    model_verdicts = {}
    verdicts = {}
    for arm in cfg["arms"]:
        rs = [recs[r["run_id"]] for r in runs if r["training_algorithm"] == arm]
        fv_pass_count = int(sum(r["final_val_pass"] for r in rs))
        mv_pass_count = int(sum(r["mid_val_pass"] for r in rs))
        med_final_acc = {str(k): float(statistics.median([r["final_test"][str(k)]["final_acc"] for r in rs])) for k in cfg["test_ks"]}
        med_mid_acc = {str(k): float(statistics.median([r["final_test"][str(k)]["mid_acc"] for r in rs])) for k in cfg["test_ks"]}
        summary[arm] = {
            "n": len(rs), "final_val_pass_count": fv_pass_count, "mid_val_pass_count": mv_pass_count,
            "median_final_val_acc": float(statistics.median([r["final_val_final_acc"] for r in rs])),
            "median_final_val_ce": float(statistics.median([r["final_val_final_ce"] for r in rs])),
            "median_mid_val_acc": float(statistics.median([r["final_val_mid_acc"] for r in rs])),
            "median_mid_val_ce": float(statistics.median([r["final_val_mid_ce"] for r in rs])),
            "median_test_final_accuracy": med_final_acc, "median_test_mid_accuracy": med_mid_acc,
            "median_test_final_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["final_ce"] for r in rs])) for k in cfg["test_ks"]},
            "median_test_mid_ce": {str(k): float(statistics.median([r["final_test"][str(k)]["mid_ce"] for r in rs])) for k in cfg["test_ks"]},
            "params": int(rs[0]["params"]), "median_cpu_seconds": float(statistics.median([r["cpu_seconds"] for r in rs])),
        }
        learned = bool(fv_pass_count == 3 and mv_pass_count == 3)
        final_ok = all(med_final_acc[k] >= float(v) for k, v in cfg["thresholds"].items())
        mid_ok = all(med_mid_acc[k] >= float(v) for k, v in cfg["thresholds"].items())
        state = "SUPPORTED" if (learned and final_ok and mid_ok) else ("NOT_SUPPORTED" if learned else "NOT_LEARNED")
        model_verdicts[arm] = state
        verdicts[arm] = f"H11_ANNEAL_COT_{arm}_{state}"
    verdicts["overall"] = "H11_RELQA_ANNEAL_COT_RL_SUPPORTED" if model_verdicts["ANNEAL_MIX_RL"] == "SUPPORTED" else "H11_RELQA_ANNEAL_COT_RL_NOT_SUPPORTED"
    vb = []
    if ana["summary"] != summary or ana["model_verdicts"] != model_verdicts or ana["verdicts"] != verdicts:
        vb.append("analysis")
    if ana["new_learning_attempts"] != 12 or ana["prior_learning_attempts"] != 2432 or ana["cumulative_learning_attempts"] != 2444:
        vb.append("ledger")
    check("analysis_summary_verdicts_and_ledger_recomputed", len(vb) == 0, f"verdicts={verdicts} model_verdicts={model_verdicts} bad={vb[:5]}")
    check("all_published_checks_final", all(c["pass"] for c in checks), f"passed={sum(c['pass'] for c in checks)}/{len(checks)}")
    rep = {
        "study": "ARC-AOS", "version": "h11_relqa_anneal_cot_rl_v3", "kind": "independent_verification",
        "pass": all(c["pass"] for c in checks), "checks_passed": sum(c["pass"] for c in checks),
        "checks_total": len(checks), "checks": checks, "verdicts": verdicts,
        "model_verdicts": model_verdicts, "new_learning_attempts": 12,
    }
    (OUT / "verification.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
