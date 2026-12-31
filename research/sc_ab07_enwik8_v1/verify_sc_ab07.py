"""Verification for SC-AB07 enwik8 byte-level packed vs sequential ARC pilot."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    base = json.loads((HERE / "baselines_main.json").read_text(encoding="utf-8"))
    checks.append(("enwik8_20m existing raw-byte split/baselines metadata exact",
                   base["data_bytes"] == 20000000 and
                   base["split"] == {"train": 18000000, "val": 1000000, "test": 1000000,
                                     "n_val": 1000000, "n_test": 1000000} and
                   base["n_eval"] == 8192 and base["vocab"] == 256 and base["context"] == 8 and
                   abs(base["unigram"]["test_token_acc"] - 0.1373291015625) < 1e-12 and
                   base["context8_majority_matched_64k_seed1"]["train_windows_sampled"] == 64000 and
                   abs(base["context8_majority_matched_64k_seed1"]["test"]["token_acc"] - 0.2452392578125) < 1e-12 and
                   base["context8_majority_matched_64k_seed1"]["test"]["n_contexts_seen"] == 55000))
    rows = list(csv.DictReader((HERE / "sc_ab07_main_runs.csv").open(encoding="utf-8")))
    summary = json.loads((HERE / "sc_ab07_main_summary.json").read_text(encoding="utf-8"))["summary"]
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        for k in ("val_ce", "val_bits_per_byte", "val_token_acc", "val_bit_mse",
                  "test_ce", "test_bits_per_byte", "test_token_acc", "test_bit_mse",
                  "test_bit_sign_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((r["variant"], r["seed"], k))
    checks.append(("SC-AB07 2 variants x5 paired seeds=10 finite runs",
                   len(rows) == 10 and set(by) == {"packed", "seq"} and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        mac = 16 * 128 * 128 + (8 * 128 * 8 if r["variant"] == "seq" else 0)
        if (int(r["width"]) != 128 or int(r["batch"]) != 64 or int(r["updates"]) != 1000 or
                int(r["context"]) != 8 or int(r["horizon"]) != 16 or
                r["read_times"] != "[8, 9, 10, 11, 12, 13, 14, 15]" or
                int(r["vocab"]) != 256 or abs(float(r["sigma2"]) - 0.5) > 1e-12 or
                int(r["params"]) != 128 * 128 or int(r["mac_per_prediction"]) != mac):
            bad.append((r["variant"], r["seed"]))
    checks.append(("SC-AB07 protocol/accounting: params16384 both; MAC packed262144 vs seq270336 (1.031x)",
                   not bad))
    bad = []
    for v, rs in by.items():
        s = summary[v]
        if s["n"] != 5 or abs(s["test_bits_per_byte_mean"] -
                             float(np.mean([float(r["test_bits_per_byte"]) for r in rs]))) > 1e-9 or \
           abs(s["test_token_acc_mean"] -
               float(np.mean([float(r["test_token_acc"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("SC-AB07 summary recomputes from10 rows", not bad))
    bp = summary["packed"]; sq = summary["seq"]
    pk = {int(r["seed"]): r for r in by["packed"]}
    ss = {int(r["seed"]): r for r in by["seq"]}
    bpb_seq_wins = sum(float(ss[i]["test_bits_per_byte"]) < float(pk[i]["test_bits_per_byte"])
                       for i in range(5))
    tok_packed_wins = sum(float(pk[i]["test_token_acc"]) > float(ss[i]["test_token_acc"])
                          for i in range(5))
    checks.append(("SC-AB07 enwik8 5-seed: seq mean test BPB5.3288 vs packed5.3449 "
                   "(-0.0161 lower) but paired BPB wins only2/5 (packed outlier seed3); "
                   "packed token acc0.134204 beats seq0.118018 (+1.62pt) 5/5 seeds; "
                   "both far above unigram BPB5.1343 and below unigram token0.13733/context8-majority0.24524",
                   abs(bp["test_bits_per_byte_mean"] - 5.344914) < 1e-5 and
                   abs(sq["test_bits_per_byte_mean"] - 5.328768) < 1e-5 and
                   sq["test_bits_per_byte_mean"] < bp["test_bits_per_byte_mean"] and
                   bpb_seq_wins == 2 and
                   abs(bp["test_token_acc_mean"] - 0.134204) < 1e-5 and
                   abs(sq["test_token_acc_mean"] - 0.118018) < 1e-5 and
                   bp["test_token_acc_mean"] > sq["test_token_acc_mean"] + 0.01 and
                   tok_packed_wins == 5 and
                   bp["test_bits_per_byte_mean"] > base["unigram"]["test_bits_per_byte_smoothed"] and
                   sq["test_bits_per_byte_mean"] > base["unigram"]["test_bits_per_byte_smoothed"] and
                   bp["test_token_acc_mean"] < base["unigram"]["test_token_acc"] and
                   sq["test_token_acc_mean"] < base["unigram"]["test_token_acc"] and
                   bp["test_token_acc_mean"] < base["context8_majority_matched_64k_seed1"]["test"]["token_acc"] and
                   sq["test_token_acc_mean"] < base["context8_majority_matched_64k_seed1"]["test"]["token_acc"] and
                   abs(sq["test_nats_per_token_mean"] - sq["test_bits_per_byte_mean"] * np.log(2.0)) < 1e-9))
    checks.append(("SC-AB07 enwik8 byte-level language pilot mixes: seq lower mean BPB non-robustly "
                   "2/5, packed token5/5; both fail language baselines -> no sequential language win",
                   sq["test_bits_per_byte_std"] > 0 and bp["test_bits_per_byte_std"] > 0 and
                   sq["test_bit_mse_mean"] > 0.65 and bp["test_bit_mse_mean"] > 0.65))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
