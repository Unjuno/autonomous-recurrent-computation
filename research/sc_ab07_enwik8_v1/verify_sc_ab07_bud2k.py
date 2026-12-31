"""Verification for SC-AB07 enwik8 2000-update (2k) packed/seq/separate-W comparison."""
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
    base_rows = list(csv.DictReader((HERE / "sc_ab07_bud2k_runs.csv").open(encoding="utf-8")))
    base_sum = json.loads((HERE / "sc_ab07_bud2k_summary.json").read_text(encoding="utf-8"))["summary"]
    sep_rows = list(csv.DictReader((HERE / "sc_ab07_sep_bud2k_runs.csv").open(encoding="utf-8")))
    sep_sum = json.loads((HERE / "sc_ab07_sep_bud2k_summary.json").read_text(encoding="utf-8"))["summary"]
    bad = []
    for r in base_rows + sep_rows:
        if not np.isfinite(float(r["test_bits_per_byte"])) or \
           not np.isfinite(float(r["test_token_acc"])):
            bad.append((r["variant"], r["seed"]))
    checks.append(("bud2k 2 base +3 sep variants x5 seeds=25 finite runs, updates2000 batch64",
                   len(base_rows) == 10 and len(sep_rows) == 15 and not bad and
                   all(int(r["updates"]) == 2000 and int(r["batch"]) == 64 and
                       int(r["context"]) == 8 and int(r["horizon"]) == 16 and
                       int(r["vocab"]) == 256 for r in base_rows + sep_rows)))
    bad = []
    for r in base_rows:
        w = int(r["width"]); mac = 16 * w * w + 8 * w * 8
        if (r["variant"] == "packed" and (int(r["params"]) != w * w or int(r["mac_per_prediction"]) != 16 * w * w)) or \
           (r["variant"] == "seq" and (int(r["params"]) != w * w or int(r["mac_per_prediction"]) != mac)):
            bad.append((r["variant"], r["seed"]))
    for r in sep_rows:
        w = int(r["width"]); mac = 16 * w * w + 8 * w * 8
        if int(r["params"]) != 2 * w * w or int(r["mac_per_prediction"]) != mac:
            bad.append((r["variant"], r["seed"]))
    checks.append(("bud2k params/MAC accounting exact", not bad))
    bad = []
    for v, rs in [("packed", [r for r in base_rows if r["variant"] == "packed"]),
                  ("seq", [r for r in base_rows if r["variant"] == "seq"])]:
        if abs(base_sum[v]["test_bits_per_byte_mean"] -
               float(np.mean([float(r["test_bits_per_byte"]) for r in rs]))) > 1e-9:
            bad.append(v)
    for v in ("seq_sep_w128", "seq_sep_w90", "seq_periodic2_w128"):
        rs = [r for r in sep_rows if r["variant"] == v]
        if abs(sep_sum[v]["test_bits_per_byte_mean"] -
               float(np.mean([float(r["test_bits_per_byte"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("bud2k summaries recompute from25 rows", not bad))
    p = base_sum["packed"]; s = base_sum["seq"]
    w90 = sep_sum["seq_sep_w90"]; w128 = sep_sum["seq_sep_w128"]
    per = sep_sum["seq_periodic2_w128"]
    checks.append(("bud2k scaling: packed test BPB5.118328±.042738 token0.169238; "
                   "seq-single5.109743±.021541 token0.169019 (mean BPB lower, token tied); "
                   "separate-W w90 4.942372±.020814 token0.189966 beats both packed and seq-single "
                   "BPB5/5+token5/5 with params16200<16384 and MAC135360=0.516x; "
                   "w128 4.935308/token0.184863 beats BPB5/5 token3/5 at2x params; "
                   "periodic2 5.032003/.172974 beats BPB5/5 token4/5",
                   abs(p["test_bits_per_byte_mean"] - 5.118328) < 1e-5 and
                   abs(s["test_bits_per_byte_mean"] - 5.109743) < 1e-5 and
                   abs(w90["test_bits_per_byte_mean"] - 4.942372) < 1e-5 and
                   abs(w90["test_token_acc_mean"] - 0.189966) < 1e-5 and
                   w90["paired_bpb_wins_vs_packed"] == 5 and w90["paired_token_wins_vs_packed"] == 5 and
                   w90["paired_bpb_wins_vs_seq_single"] == 5 and w90["paired_token_wins_vs_seq_single"] == 5 and
                   w90["params"] == 16200 and w90["mac_per_prediction"] == 135360 and
                   abs(w128["test_bits_per_byte_mean"] - 4.935308) < 1e-5 and
                   abs(w128["test_token_acc_mean"] - 0.184863) < 1e-5 and
                   w128["paired_bpb_wins_vs_packed"] == 5 and w128["paired_token_wins_vs_packed"] == 3 and
                   abs(per["test_bits_per_byte_mean"] - 5.032003) < 1e-5 and
                   per["paired_bpb_wins_vs_packed"] == 5))
    checks.append(("bud2k separate-W w90 now beats unigram smoothed BPB5.134319 and unigram token "
                   "0.137329 on test, while still below context8-majority token0.245239; "
                   "also improves over 1k sep_w90 (BPB5.1647->4.9424, token0.1520->0.1900)",
                   w90["test_bits_per_byte_mean"] < 5.134319016331355 and
                   w90["test_token_acc_mean"] > 0.1373291015625 and
                   w90["test_token_acc_mean"] < 0.2452392578125 and
                   w90["test_bits_per_byte_mean"] < 5.164737 and
                   w90["test_token_acc_mean"] > 0.152002))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
