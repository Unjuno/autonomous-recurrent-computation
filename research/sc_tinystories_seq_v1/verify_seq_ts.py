"""Verification for larger-language-budget separate-W comparison on nextnext TinyStories."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
CHUNK_SHA = "0e73be722872036f7a80e7111a9a534e838c281190a9705e12869b17883ef2d6"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    base = json.loads((ROOT / "research" / "arc_tinystories_nextnext128_v1" /
                       "data_baselines.json").read_text(encoding="utf-8"))
    checks.append(("fresh nextnext128MiB 24MiB-train data provenance exact",
                   base["prefix_sha256"] == CHUNK_SHA and
                   base["n_train_windows"] == 25165824 and
                   base["epoch_updates"]["batch4096"] == 6144 and
                   abs(base["baselines"]["context8_majority"]["test_eval"]["token_acc"] - 0.7203369140625) < 1e-12))
    rows = list(csv.DictReader((HERE / "seq_ts_main_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "seq_ts_main_summary.json").read_text(encoding="utf-8"))["summary"]
    expected = {"packed_w128", "seq_single_w128", "seq_sep_w128", "seq_sep_w90"}
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["variant"], r["seed"], k))
    checks.append(("seq_ts 4 variants x2 seeds=8 finite full-epoch runs",
                   len(rows) == 8 and set(by) == expected and not bad and
                   all(len(v) == 2 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1)
                       for v in by.values())))
    bad = []
    for r in rows:
        if r["variant"] == "packed_w128":
            ok = (int(r["width"]) == 128 and int(r["params"]) == 16384 and
                  int(r["mac_per_prediction"]) == 19 * 128 * 128 and int(r["horizon"]) == 19)
        elif r["variant"] == "seq_single_w128":
            ok = (int(r["width"]) == 128 and int(r["params"]) == 16384 and
                  int(r["mac_per_prediction"]) == 27 * 128 * 128 + 8 * 128 * 4 and
                  int(r["horizon"]) == 27 and r["separate"] == "False")
        elif r["variant"] == "seq_sep_w128":
            ok = (int(r["width"]) == 128 and int(r["params"]) == 32768 and
                  int(r["mac_per_prediction"]) == 27 * 128 * 128 + 8 * 128 * 4 and
                  int(r["horizon"]) == 27 and r["separate"] == "True")
        else:
            ok = (int(r["width"]) == 90 and int(r["params"]) == 16200 and
                  int(r["mac_per_prediction"]) == 27 * 90 * 90 + 8 * 90 * 4 and
                  int(r["horizon"]) == 27 and r["separate"] == "True")
        if (not ok or int(r["batch"]) != 4096 or int(r["updates"]) != 6144 or
                int(r["epoch_windows"]) != 25165824 or r["full_epoch"] != "True" or
                int(r["context"]) != 8 or int(r["out_bits"]) != 15 or
                abs(float(r["sigma2"]) - 0.9375) > 1e-12):
            bad.append((r["variant"], r["seed"]))
    checks.append(("seq_ts full-epoch protocol/params/MAC accounting", not bad))
    bad = []
    for v, rs in by.items():
        s = summ[v]
        if s["n"] != 2 or abs(s["test_bpc_mean"] - float(np.mean([float(r["test_bpc"]) for r in rs]))) > 1e-9 or \
           abs(s["test_token_acc_mean"] - float(np.mean([float(r["test_token_acc"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("seq_ts summary recomputes from8 rows", not bad))
    p = summ["packed_w128"]; s = summ["seq_single_w128"]
    s90 = summ["seq_sep_w90"]; s128 = summ["seq_sep_w128"]
    def wins(a, b, key):
        ra = {int(r["seed"]): r for r in by[a]}
        rb = {int(r["seed"]): r for r in by[b]}
        return sum(float(ra[i][key]) > float(rb[i][key]) for i in (0, 1)) if key == "test_token_acc" else \
            sum(float(ra[i][key]) < float(rb[i][key]) for i in (0, 1))
    checks.append(("seq_ts full24MiB TinyStories metric values: packed w128 test0.609009/1.778303; "
                   "seq-single w128 0.590820/1.849549; seq-sep w90 0.614441/1.737239; "
                   "seq-sep w128 0.643433/1.599125",
                   abs(p["test_token_acc_mean"] - 0.609009) < 1e-5 and
                   abs(p["test_bpc_mean"] - 1.778303) < 1e-5 and
                   abs(s["test_token_acc_mean"] - 0.590820) < 1e-5 and
                   abs(s["test_bpc_mean"] - 1.849549) < 1e-5 and
                   abs(s90["test_token_acc_mean"] - 0.614441) < 1e-5 and
                   abs(s90["test_bpc_mean"] - 1.737239) < 1e-5 and
                   abs(s128["test_token_acc_mean"] - 0.643433) < 1e-5 and
                   abs(s128["test_bpc_mean"] - 1.599125) < 1e-5))
    checks.append(("seq_ts separate-W w90 beats packed on token+BPC 2/2 seeds "
                   "(+0.54pt/-0.0411 BPC) with params16200<16384 and MAC221580=0.712x packed; "
                   "w128 beats packed 2/2 (+3.44pt/-0.1792 BPC) but params32768/MAC446464; "
                   "single-W sequential is WORSE than packed 2/2 on both (token-1.82pt/BPC+0.0712) "
                   "-> improvement comes from phase-separated W, not sequential ingestion",
                   wins("seq_sep_w90", "packed_w128", "test_token_acc") == 2 and
                   wins("seq_sep_w90", "packed_w128", "test_bpc") == 2 and
                   s90["test_token_acc_mean"] > p["test_token_acc_mean"] + 0.005 and
                   s90["test_bpc_mean"] < p["test_bpc_mean"] - 0.03 and
                   s90["params"] == 16200 and s90["params"] < p["params"] and
                   s90["mac_per_prediction"] == 221580 and
                   abs(s90["mac_per_prediction"] / p["mac_per_prediction"] - 0.7118) < 0.001 and
                   wins("seq_sep_w128", "packed_w128", "test_token_acc") == 2 and
                   wins("seq_sep_w128", "packed_w128", "test_bpc") == 2 and
                   s128["test_token_acc_mean"] > p["test_token_acc_mean"] + 0.03 and
                   s128["test_bpc_mean"] < p["test_bpc_mean"] - 0.15 and
                   s128["params"] == 32768 and s128["mac_per_prediction"] == 446464 and
                   wins("seq_single_w128", "packed_w128", "test_token_acc") == 0 and
                   wins("seq_single_w128", "packed_w128", "test_bpc") == 0 and
                   s["test_token_acc_mean"] < p["test_token_acc_mean"] and
                   s["test_bpc_mean"] > p["test_bpc_mean"]))
    checks.append(("seq_ts budget/limits: sep_w128 beats sep_w90 on BPB/token but uses2x params/MAC; "
                   "all width<=128 variants remain far below full ARC1024 EMA .7053/1.2625, "
                   "matched TF .7024/1.2294, context8-majority .7203; sep_w90 wall117s vs packed95s "
                   "-> latency ~23% slower despite lower MAC (no speed win)",
                   s128["test_token_acc_mean"] > s90["test_token_acc_mean"] and
                   s128["test_bpc_mean"] < s90["test_bpc_mean"] and
                   s128["params"] / s90["params"] > 2.0 and
                   s128["mac_per_prediction"] / s90["mac_per_prediction"] > 2.0 and
                   p["test_token_acc_mean"] < 0.705322265625 and
                   s128["test_token_acc_mean"] < 0.7203369140625 and
                   s90["wall_seconds_mean"] > p["wall_seconds_mean"] * 1.1))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
