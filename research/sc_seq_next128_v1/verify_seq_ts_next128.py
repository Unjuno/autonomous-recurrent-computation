"""Verification for width1024-class separate-W sequential ARC on fresh next128 20MiB full epoch."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
CHUNK_SHA = "3cf5e2afa2738c0ff474b24533a6e2fb8022879ab727d41dd3beba6209897ead"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    base = json.loads((ROOT / "research" / "arc_tinystories_next128_v1" /
                       "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("fresh next128 20MiB-train data provenance exact",
                   base["prefix_sha256"] == CHUNK_SHA and
                   base["n_train_windows"] == 20971520 and
                   base["epoch_updates"]["batch4096"] == 5120 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.725830078125) < 1e-12))
    all_rows = []
    for tag in ("w724", "w1024"):
        rows = list(csv.DictReader((HERE / f"seq_ts_next128_{tag}_runs.csv").open(encoding="utf-8")))
        all_rows.extend([(tag, r) for r in rows])
    bad = []
    for tag, r in all_rows:
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((tag, r["seed"], k))
    checks.append(("seq_ts_next128 w724+w1024 x seeds0,1=4 finite full-epoch runs",
                   len(all_rows) == 4 and not bad and
                   sorted((t, int(r["seed"])) for t, r in all_rows) ==
                   [("w1024", 0), ("w1024", 1), ("w724", 0), ("w724", 1)]))
    bad = []
    for tag, r in all_rows:
        w = int(r["width"])
        params = 2 * w * w
        mac = 27 * w * w + 8 * w * 4
        if (int(r["params"]) != params or int(r["mac_per_prediction"]) != mac or
                int(r["batch"]) != 4096 or int(r["updates"]) != 5120 or
                int(r["epoch_windows"]) != 20971520 or r["full_epoch"] != "True" or
                int(r["context"]) != 8 or int(r["horizon"]) != 27 or
                int(r["out_bits"]) != 15 or abs(float(r["sigma2"]) - 0.9375) > 1e-12 or
                r["separate"] != "True"):
            bad.append((tag, r["seed"]))
    checks.append(("seq_ts_next128 protocol/params/MAC accounting", not bad))
    bad = []
    for tag in ("w724", "w1024"):
        rows = [r for _, r in all_rows if _ == tag]
        summ = json.loads((HERE / f"seq_ts_next128_{tag}_summary.json").read_text(encoding="utf-8"))["summary"]
        v = f"seq_sep_{tag}"
        if summ[v]["n"] != 2 or abs(summ[v]["test_bpc_mean"] - float(np.mean([float(r["test_bpc"]) for r in rows]))) > 1e-9:
            bad.append(tag)
    checks.append(("seq_ts_next128 summaries recompute from rows", not bad))
    w724 = json.loads((HERE / "seq_ts_next128_w724_summary.json").read_text(encoding="utf-8"))["summary"]["seq_sep_w724"]
    w1024 = json.loads((HERE / "seq_ts_next128_w1024_summary.json").read_text(encoding="utf-8"))["summary"]["seq_sep_w1024"]
    r724 = {int(r["seed"]): r for t, r in all_rows if t == "w724"}
    r1024 = {int(r["seed"]): r for t, r in all_rows if t == "w1024"}
    checks.append(("scaled separate-W negative/unstable at fixed lr1e-3: w724 seed0 collapses "
                   "test0.4341/BPB2.6622 while seed1 reaches0.7107/1.2815 (huge seed variance "
                   "test token sd0.1956/BPB sd0.9763); w1024 both seeds collapse ~0.3248±.0063 / "
                   "BPB3.1473±.0045 far below packed ARC1024 0.7126/1.2664 and matched TF0.7167/1.2259",
                   abs(w724["test_token_acc_mean"] - 0.572388) < 1e-5 and
                   abs(w724["test_bpc_mean"] - 1.971822) < 1e-5 and
                   w724["test_token_acc_std"] > 0.15 and w724["test_bpc_std"] > 0.8 and
                   abs(float(r724[0]["test_token_acc"]) - 0.4341) < 0.002 and
                   abs(float(r724[0]["test_bpc"]) - 2.6622) < 0.01 and
                   abs(float(r724[1]["test_token_acc"]) - 0.7107) < 0.002 and
                   abs(float(r724[1]["test_bpc"]) - 1.2815) < 0.01 and
                   abs(w1024["test_token_acc_mean"] - 0.324768) < 1e-5 and
                   abs(w1024["test_bpc_mean"] - 3.147260) < 1e-5 and
                   w1024["test_token_acc_std"] < 0.02 and
                   float(r1024[0]["test_token_acc"]) < 0.4 and
                   float(r1024[1]["test_token_acc"]) < 0.4))
    checks.append(("even w724 good seed1(0.7107/1.2815) loses to packed ARC1024 seeds0/1 "
                   "(0.7126/1.2664,0.7146/1.2671) both metrics and matched TF; budget/wall: "
                   "w724 params1048352~packed1048576 MAC0.712x wall643s vs packed724s (faster than "
                   "packed but ~1.75x slower than matched TF367s); w1024 params2.10M/MAC1.423x "
                   "wall1009s (~1.39x packed,~2.75x matched TF); no frontier/robust gain",
                   float(r724[1]["test_token_acc"]) < 0.712646484375 and
                   float(r724[1]["test_bpc"]) > 1.2664293340890673 and
                   float(r724[1]["test_token_acc"]) < 0.7166748046875 and
                   float(r724[1]["test_bpc"]) > 1.2259412536653547 and
                   w724["params"] == 1048352 and w1024["params"] == 2097152 and
                   w724["mac_per_prediction"] == 14175920 and
                   w1024["mac_per_prediction"] == 28344320 and
                   w724["wall_seconds_mean"] < 723.8 and
                   w1024["wall_seconds_mean"] > 723.8 * 1.3 and
                   w724["wall_seconds_mean"] > 366.8 * 1.5))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
