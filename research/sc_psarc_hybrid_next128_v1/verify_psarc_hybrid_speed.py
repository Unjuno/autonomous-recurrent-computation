"""Verification for hybrid inference-speed receipts (as-implemented vs plain-phi, same-session)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    checks = []
    for seed in (0, 1):
        j = json.loads((HERE / f"speed_bench_hybrid_next128_fast_s{seed}.json").read_text(encoding="utf-8"))
        rows = j["rows"]
        ok = (len(rows) == 2 and {r["batch"] for r in rows} == {1, 512} and
              all(r["max_abs_out_diff"] == 0.0 and r["decode_identical"] and
                  r["plain_phi_eval_ms_median"] < r["as_implemented_ms_median"] and
                  r["speedup_plain_vs_impl"] > 1.25 for r in rows))
        checks.append((f"seed{seed} plain-phi eval bitwise identical (max diff0.0, decode "
                       f"identical) and1.3-1.8x faster same-process than custom _PhiFn", ok))
    j = json.loads((HERE / "speed_compare_same_session_next128.json").read_text(encoding="utf-8"))
    rows = {r["batch"]: r for r in j["rows"]}
    ok = (set(rows) == {1, 512} and all(
        abs(r["latency_ratio_hybrid_plain_vs_packed_arc"] -
            r["hybrid_plain_phi_eval"]["median_ms"] /
            r["packed_arc1024_h19_graph"]["median_ms"]) < 1e-12 and
        abs(r["latency_ratio_hybrid_plain_vs_tf_match"] -
            r["hybrid_plain_phi_eval"]["median_ms"] /
            r["tf_match1024_h19_graph"]["median_ms"]) < 1e-12
        for r in rows.values()))
    checks.append(("same-session hybrid plain vs packed ARC / matched TF ratios exact; "
                   "packed ARC graph 41.60/40.19ms, TF4.25/11.36ms, hybrid35.37/37.58ms",
                   ok and
                   abs(rows[1]["latency_ratio_hybrid_plain_vs_packed_arc"] - 0.8502663443828451) < 1e-9 and
                   abs(rows[512]["latency_ratio_hybrid_plain_vs_packed_arc"] - 0.9352383536363749) < 1e-9 and
                   abs(rows[1]["latency_ratio_hybrid_plain_vs_tf_match"] - 8.330978041772543) < 1e-9 and
                   abs(rows[512]["latency_ratio_hybrid_plain_vs_tf_match"] - 3.3079343602064006) < 1e-9))
    checks.append(("same-session baselines are explicitly synthetic random-weight graphs; "
                   "hybrid is trained raw s0 checkpoint; documented no-quality-claim limit",
                   "deterministic random weights" in j["baseline_weights"] and
                   "synthetic baselines" in j["limits"] and
                   "raw trained weights" in j["hybrid_checkpoint"]))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad


if __name__ == "__main__":
    main()
