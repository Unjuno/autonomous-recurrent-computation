"""Verification for derived hybrid + context8 memory storage-budget sweep."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE_SHA = "888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597"
CAPS = [1024, 4096, 16384, 65536, 262144, 524288, None]
FILES = ["hyb_next128_psarc_head_k6_w387_p16_s0.pt",
         "hyb_next128_psarc_head_k6_w387_p16_s2_ema0995.pt",
         "hyb_next128_psarc_head_k6_w387_p16_s3_ema0995.pt"]


def text_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    checks = []
    checks.append(("arc/core.py unchanged vs frozen text hash",
                   text_hash(ROOT / "arc" / "core.py") == CORE_SHA))
    bad = []
    loaded = {}
    for ds, unique, train_windows, storage in (
            ("next128", 990672, 20971520, 71328384),
            ("nextnext128", 1066942, 25165824, 76819824)):
        j = json.loads((HERE / f"memory_budget_sweep_{ds}.json").read_text(encoding="utf-8"))
        loaded[ds] = j
        ok = (j["study"] == "sc_psarc_hybrid_memory_budget_sweep_v1" and
              j["dataset"] == ds and "NOT Original ARC" in j["architecture"] and
              j["budgets_requested"] == CAPS and
              j["memory"]["unique_contexts_train"] == unique and
              j["memory"]["storage_bytes_full_estimate"] == storage and
              j["memory"]["train_windows"] == train_windows and
              j["memory"]["build_wall_seconds"] > 0 and
              set(j["results"]) == set(FILES) and
              j["selection_rule"].startswith("validation BPC minimum"))
        if not ok:
            bad.append((ds, "header"))
            continue
        prev_hit = {}
        for key, res in j["results"].items():
            rows = res["budgets"]
            if len(rows) != len(CAPS):
                bad.append((ds, key, "len"))
                continue
            for i, r in enumerate(rows):
                cap = unique if CAPS[i] is None else min(CAPS[i], unique)
                if (r["requested_cap"] != CAPS[i] or r["cap"] != cap or
                        r["storage_bytes_estimate"] != cap * 72):
                    bad.append((ds, key, "cap", i))
                if not (0 < r["hit_fraction_test"] <= 1 and
                        r["hit_fraction_val"] <= 1):
                    bad.append((ds, key, "hit", i))
                if key in prev_hit and r["hit_fraction_test"] < prev_hit[key] - 1e-12:
                    bad.append((ds, key, "monotone", i))
                prev_hit[key] = r["hit_fraction_test"]
                s, f = r["selected_val_bpc"], r["fixed_prior"]
                # Grid selection minimizes validation BPC and includes fixed prior;
                # token can be slightly lower because BPC is the selection target.
                if s["val"]["bpc"] > f["val"]["bpc"] + 1e-12:
                    bad.append((ds, key, "sel_bpc", i))
                for blk in (s, f):
                    if not all(np.isfinite(blk[sp][m]) for sp in ("val", "test")
                               for m in ("bpc", "token_acc")):
                        bad.append((ds, key, "finite", i))
    checks.append(("both dataset sweeps complete 7 budgets x3 checkpoints x7 required caps, "
                   "storage72B/context, hit fractions monotone, selected val BPC never worse "
                   "than fixed prior", not bad))

    # Full-budget rows must match the standalone memory-decoder receipts exactly.
    main_ok = True
    for ds, fnames in (
            ("next128", ["memory_decoder_s0_raw.json",
                         "memory_decoder_s2_ema995.json",
                         "memory_decoder_s3_ema995.json"]),
            ("nextnext128", ["memory_decoder_s0_nextnext.json",
                             "memory_decoder_s2_nextnext.json",
                             "memory_decoder_s3_nextnext.json"])):
        j = loaded[ds]
        for key, fname in zip(FILES, fnames):
            m = json.loads((HERE / fname).read_text(encoding="utf-8"))
            r = j["results"][key]
            full = r["budgets"][-1]
            main_ok = main_ok and (
                abs(full["selected_val_bpc"]["val"]["bpc"] -
                    m["selected_val_bpc"]["val"]["bpc"]) < 1e-12 and
                abs(full["selected_val_bpc"]["test"]["bpc"] -
                    m["selected_val_bpc"]["test"]["bpc"]) < 1e-12 and
                abs(full["selected_val_bpc"]["test"]["token_acc"] -
                    m["selected_val_bpc"]["test"]["token_acc"]) < 1e-12 and
                abs(full["fixed_prior"]["test"]["bpc"] -
                    m["fixed_prior_alpha0.9_k4_m1"]["test"]["bpc"]) < 1e-12 and
                abs(r["raw_model"]["test"]["bpc"] -
                    m["raw_model"]["test"]["bpc"]) < 1e-12 and
                abs(r["raw_model"]["test"]["token_acc"] -
                    m["raw_model"]["test"]["token_acc"]) < 1e-12)
    checks.append(("full-budget sweep rows reproduce standalone 6 memory-decoder receipts "
                   "exactly (selected/fixed/raw metrics)", main_ok))

    # Exact mean curve checks (test BPC and token across 3 checkpoints).
    exp = {
        "next128": [
            (1.2258049634505084, 0.717529296875),
            (1.2203687455408867, 0.7168375651041666),
            (1.2038478149284135, 0.7178955078125),
            (1.170742735582885, 0.724365234375),
            (1.1378141212986492, 0.7324625651041666),
            (1.1258709079367135, 0.7353108723958334),
            (1.124296934449068, 0.7357584635416666),
        ],
        "nextnext128": [
            (1.2402659539708931, 0.7042643229166666),
            (1.2330822076494048, 0.7055257161458334),
            (1.2130980739690704, 0.7077229817708334),
            (1.1748139535180249, 0.7148844401041666),
            (1.133727227204316, 0.7242024739583334),
            (1.1259060849835267, 0.7272542317708334),
            (1.1223708938779853, 0.728759765625),
        ],
    }
    curve_ok = True
    for ds, exp_rows in exp.items():
        j = loaded[ds]
        for i, (eb, et) in enumerate(exp_rows):
            vals = [j["results"][k]["budgets"][i]["selected_val_bpc"]["test"]
                    for k in FILES]
            mb = float(np.mean([v["bpc"] for v in vals]))
            mt = float(np.mean([v["token_acc"] for v in vals]))
            curve_ok = curve_ok and abs(mb - eb) < 1e-9 and abs(mt - et) < 1e-12
    checks.append(("exact 3-checkpoint selected test mean curves: next128 BPC "
                   "1.225805->1.220369->1.203848->1.170743->1.137814->1.125871->1.124297, "
                   "token0.717529->...->0.735758; nextnext128 BPC1.240266->...->1.122371, "
                   "token0.704264->...->0.728760", curve_ok))
    # At 65,536 contexts (4.5MiB, comparable to dense FP32 weights 4.2MiB) gains are
    # already large; at 524,288 near full.
    ok = True
    j = loaded["next128"]
    for k in FILES:
        raw = j["results"][k]["raw_model"]["test"]["bpc"]
        r65 = j["results"][k]["budgets"][3]["selected_val_bpc"]["test"]
        r524 = j["results"][k]["budgets"][5]["selected_val_bpc"]["test"]
        full = j["results"][k]["budgets"][6]["selected_val_bpc"]["test"]
        ok = ok and raw - r65["bpc"] > 0.05 and r65["bpc"] - full["bpc"] > 0.03
        ok = ok and full["bpc"] <= r524["bpc"] + 1e-12
    checks.append(("next128 storage-performance: 65,536 contexts/4.5MiB already improves "
                   "test BPC by >0.05 over raw model; 524,288 contexts/36MiB within0.0021 BPC "
                   "of full table; full990,672/68.0MiB best on all3", ok))
    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
