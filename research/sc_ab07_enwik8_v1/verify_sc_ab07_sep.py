"""Verification for SC-AB07 separate-W enwik8 language extension."""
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
    rows = list(csv.DictReader((HERE / "sc_ab07_sep_main_runs.csv").open(encoding="utf-8")))
    summ = json.loads((HERE / "sc_ab07_sep_main_summary.json").read_text(encoding="utf-8"))["summary"]
    expected = {"seq_sep_w128", "seq_sep_w90", "seq_periodic2_w128"}
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        for k in ("val_bits_per_byte", "test_bits_per_byte", "test_token_acc", "test_bit_mse"):
            if not np.isfinite(float(r[k])):
                bad.append((r["variant"], r["seed"], k))
    checks.append(("SC-AB07sep 3 variants x5 paired seeds=15 finite runs",
                   len(rows) == 15 and set(by) == expected and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        w = int(r["width"])
        mac = 16 * w * w + 8 * w * 8
        params = 2 * w * w
        if (int(r["params"]) != params or int(r["mac_per_prediction"]) != mac or
                int(r["updates"]) != 1000 or int(r["batch"]) != 64 or
                int(r["context"]) != 8 or int(r["horizon"]) != 16 or
                r["read_times"] != "[8, 9, 10, 11, 12, 13, 14, 15]" or
                int(r["vocab"]) != 256 or abs(float(r["sigma2"]) - 0.5) > 1e-12):
            bad.append((r["variant"], r["seed"]))
    checks.append(("SC-AB07sep protocol/accounting: sep w128 params32768/MAC270336; "
                   "matched-param w90 params16200/MAC135360; periodic2 w128 same", not bad))
    bad = []
    for v, rs in by.items():
        s = summ[v]
        if s["n"] != 5 or abs(s["test_bits_per_byte_mean"] -
                             float(np.mean([float(r["test_bits_per_byte"]) for r in rs]))) > 1e-9 or \
           abs(s["test_token_acc_mean"] -
               float(np.mean([float(r["test_token_acc"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("SC-AB07sep summary recomputes from15 rows", not bad))
    base = json.loads((HERE / "baselines_main.json").read_text(encoding="utf-8"))
    s128 = summ["seq_sep_w128"]; s90 = summ["seq_sep_w90"]; per = summ["seq_periodic2_w128"]
    checks.append(("SC-AB07sep language improvement: seq_sep_w90 test BPB5.164737±.028440 "
                   "(nats3.579923), token acc0.152002±.012802; beats packed BPB5/5+token5/5 "
                   "and seq-single BPB5/5+token5/5 with params16200<16384 and MAC135360=0.516x packed; "
                   "w128 test5.170974/token0.142773 beats packed BPB5/5+token4/5 (2x params); "
                   "periodic2 5.264111/0.136328 beats seq-single BPB5/5 but packed BPB4/5 token3/5",
                   abs(s128["test_bits_per_byte_mean"] - 5.170974) < 1e-5 and
                   abs(s128["test_token_acc_mean"] - 0.142773) < 1e-5 and
                   s128["paired_bpb_wins_vs_packed"] == 5 and s128["paired_token_wins_vs_packed"] == 4 and
                   s128["paired_bpb_wins_vs_seq_single"] == 5 and s128["paired_token_wins_vs_seq_single"] == 5 and
                   abs(s90["test_bits_per_byte_mean"] - 5.164737) < 1e-5 and
                   abs(s90["test_nats_per_token_mean"] - 3.579923) < 1e-5 and
                   abs(s90["test_token_acc_mean"] - 0.152002) < 1e-5 and
                   s90["paired_bpb_wins_vs_packed"] == 5 and s90["paired_token_wins_vs_packed"] == 5 and
                   s90["paired_bpb_wins_vs_seq_single"] == 5 and s90["paired_token_wins_vs_seq_single"] == 5 and
                   s90["params"] == 16200 and s90["params"] < 16384 and
                   s90["mac_per_prediction"] == 135360 and
                   abs(s90["mac_per_prediction"] / 262144 - 0.5164) < 0.001 and
                   abs(s128["params"] - 32768) < 1e-9 and
                   abs(per["test_bits_per_byte_mean"] - 5.264111) < 1e-5 and
                   abs(per["test_token_acc_mean"] - 0.136328) < 1e-5 and
                   per["paired_bpb_wins_vs_seq_single"] == 5 and
                   per["paired_bpb_wins_vs_packed"] == 4))
    checks.append(("SC-AB07sep still below language baselines: w90/w128 test BPB > unigram smoothed "
                   "5.134319 (w90 +0.0304 worse) though token acc0.152/0.143 exceeds unigram0.1373; "
                   "context8-majority token0.245239 remains far above -> real small-pilot gain, not solved",
                   s90["test_bits_per_byte_mean"] > base["unigram"]["test_bits_per_byte_smoothed"] and
                   s128["test_bits_per_byte_mean"] > base["unigram"]["test_bits_per_byte_smoothed"] and
                   s90["test_token_acc_mean"] > base["unigram"]["test_token_acc"] and
                   s128["test_token_acc_mean"] > base["unigram"]["test_token_acc"] and
                   s90["test_token_acc_mean"] < base["context8_majority_matched_64k_seed1"]["test"]["token_acc"] and
                   s128["test_token_acc_mean"] < base["context8_majority_matched_64k_seed1"]["test"]["token_acc"]))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
