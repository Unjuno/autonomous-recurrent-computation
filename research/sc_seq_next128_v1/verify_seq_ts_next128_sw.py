"""Verification for width724 init/lr validation sweep on fresh next128 full-epoch data."""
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
    specs = {
        "sw_n_lr3": ("normal", 3e-4),
        "sw_n_lr6": ("normal", 6e-4),
        "sw_o_lr10": ("orth", 1e-3),
        "sw_o_lr6": ("orth", 6e-4),
        "sw_o_lr3": ("orth", 3e-4),
    }
    data = {}
    bad = []
    for tag, (init, lr) in specs.items():
        rows = list(csv.DictReader((HERE / f"seq_ts_next128_{tag}_runs.csv").open(encoding="utf-8")))
        summ = json.loads((HERE / f"seq_ts_next128_{tag}_summary.json").read_text(encoding="utf-8"))
        if len(rows) != 1 or int(rows[0]["seed"]) != 0:
            bad.append((tag, "rows"))
            continue
        r = rows[0]
        s = summ["summary"]["seq_sep_w724"]
        data[tag] = (r, s, summ)
        if (int(r["width"]) != 724 or int(r["params"]) != 1048352 or
                int(r["mac_per_prediction"]) != 14175920 or int(r["updates"]) != 400 or
                int(r["batch"]) != 4096 or int(r["horizon"]) != 27 or
                r["init"] != init or abs(float(r["lr_hi"]) - lr) > 1e-12 or
                summ["init"] != init or abs(summ["lr_hi"] - lr) > 1e-12):
            bad.append((tag, "protocol"))
        for k in ("val_bpc", "val_token_acc", "test_bpc", "test_token_acc"):
            if not np.isfinite(float(r[k])):
                bad.append((tag, k))
        if abs(s["test_bpc_mean"] - float(r["test_bpc"])) > 1e-9 or \
           abs(s["val_bpc_mean"] - float(r["val_bpc"])) > 1e-9:
            bad.append((tag, "summary"))
    checks.append(("w724 init/lr sweep 5 configs seed0 updates400 finite and protocol/summary exact",
                   len(data) == 5 and not bad))
    vals = {t: (data[t][1]["val_token_acc_mean"], data[t][1]["val_bpc_mean"],
                data[t][1]["test_token_acc_mean"], data[t][1]["test_bpc_mean"])
            for t in specs}
    best = min(vals, key=lambda t: vals[t][1])
    checks.append(("orthogonal init stabilizes/improves w724: at lr6 orth val0.6305/1.6762 vs "
                   "normal0.6144/1.7446; lr3 orth0.6162/1.7632 vs normal0.6115/1.7862; "
                   "validation-BPC-selected orth lr1e-3 val0.6293/1.6517 test0.6406/1.6101 "
                   "(no collapse at400 updates) -> run full epoch",
                   best == "sw_o_lr10" and
                   vals["sw_o_lr6"][0] > vals["sw_n_lr6"][0] and
                   vals["sw_o_lr6"][1] < vals["sw_n_lr6"][1] and
                   vals["sw_o_lr3"][1] < vals["sw_n_lr3"][1] and
                   abs(vals["sw_o_lr10"][0] - 0.6293) < 0.002 and
                   abs(vals["sw_o_lr10"][1] - 1.6517) < 0.003 and
                   abs(vals["sw_o_lr10"][2] - 0.6406) < 0.002 and
                   abs(vals["sw_o_lr10"][3] - 1.6101) < 0.003))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
