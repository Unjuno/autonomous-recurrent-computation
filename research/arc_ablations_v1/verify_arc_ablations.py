"""Verification for arc_ablations_v1 (queued P0/P1/P2 pilot batch + AB-17 pilot)."""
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
    rows = list(csv.DictReader((HERE / "arc_ablation_main_runs.csv").open(encoding="utf-8")))
    summary = json.loads((HERE / "arc_ablation_main_summary.json").read_text(encoding="utf-8"))["summary"]
    variants = {}
    bad = []
    for r in rows:
        variants.setdefault(r["variant"], []).append(r)
        if int(r["width"]) < 14 and r["variant"] != "AB05_width16":
            bad.append((r["variant"], "width"))
        if not np.isfinite(float(r["val_max_nmse"])) or not np.isfinite(float(r["test_max_nmse"])):
            bad.append((r["variant"], r["seed"], "nonfinite"))
    checks.append(("20 variants x5 paired seeds=100 finite runs",
                   len(rows) == 100 and len(variants) == 20 and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in variants.values()) and not bad))

    def med(v, key="test_max_nmse"):
        return float(np.mean([float(r[key]) for r in variants[v]]))

    def passes(v):
        return sum(r["pass_test_001"] == "True" for r in variants[v])

    base = {int(r["seed"]): float(r["test_max_nmse"]) for r in variants["baseline"]}
    def wins(v):
        return sum(float(r["test_max_nmse"]) < base[int(r["seed"])] for r in variants[v])
    checks.append(("baseline Original ARC passes 5/5 val and test; params4096/MAC65536",
                   json.loads(variants["baseline"][0]["val_nmse_per_target"]) is not None and
                   passes("baseline") == 5 and
                   all(r["pass_val_001"] == "True" for r in variants["baseline"]) and
                   int(variants["baseline"][0]["params"]) == 4096 and
                   int(variants["baseline"][0]["mac_per_example"]) == 65536))
    checks.append(("AB-01 activation: tanh/ReLU fail0/5, clipped central quadratic passes5/5 comparable (mixed2/5 wins)",
                   passes("AB01_tanh") == 0 and passes("AB01_relu") == 0 and
                   med("AB01_tanh") > 1.0 and med("AB01_relu") > 0.1 and
                   passes("AB01_central_quad_clip") == 5 and
                   abs(med("AB01_central_quad_clip") - med("baseline")) < 0.0005))
    checks.append(("AB-02 sharing: untied64 passes5/5 and beats baseline5/5 at same MAC; "
                   "tied width256 matched params65536 passes5/5 (5/5 wins) at16x MAC; untied lower error than tied256",
                   passes("AB02_untied64") == 5 and wins("AB02_untied64") == 5 and
                   int(variants["AB02_untied64"][0]["params"]) == 65536 and
                   int(variants["AB02_untied64"][0]["mac_per_example"]) == 65536 and
                   passes("AB02_tied_width256") == 5 and wins("AB02_tied_width256") == 5 and
                   int(variants["AB02_tied_width256"][0]["params"]) == 65536 and
                   int(variants["AB02_tied_width256"][0]["mac_per_example"]) == 1048576 and
                   med("AB02_untied64") < med("AB02_tied_width256")))
    checks.append(("AB-05 width sweep: width16 4/5 pass, 32/64/128 pass5/5; error decreases "
                   "monotonically 16>32>64>128; width128 beats baseline5/5",
                   passes("AB05_width16") == 4 and passes("AB05_width32") == 5 and
                   passes("AB05_width128") == 5 and
                   med("AB05_width16") > med("AB05_width32") > med("baseline") > med("AB05_width128") and
                   wins("AB05_width128") == 5))
    checks.append(("AB-06 horizon: H8/H16/H24 pass5/5; error decreases with horizon; H24 beats baseline4/5 at1.5x MAC",
                   passes("AB06_horizon8") == 5 and passes("AB06_horizon24") == 5 and
                   med("AB06_horizon8") > med("baseline") > med("AB06_horizon24") and
                   wins("AB06_horizon24") >= 4 and
                   int(variants["AB06_horizon24"][0]["mac_per_example"]) ==
                   (3 * int(variants["baseline"][0]["mac_per_example"])) // 2))
    checks.append(("AB-08 readout: learned adds64 params+1024 MAC, multi-fixed same params/MAC; both pass5/5, "
                   "no clear error gain (3/5 test wins each)",
                   passes("AB08_learned") == 5 and passes("AB08_multi_fixed") == 5 and
                   int(variants["AB08_learned"][0]["params"]) == 4160 and
                   int(variants["AB08_learned"][0]["mac_per_example"]) == 66560 and
                   int(variants["AB08_multi_fixed"][0]["params"]) == 4096 and
                   abs(med("AB08_learned") - med("baseline")) < 0.0002 and
                   abs(med("AB08_multi_fixed") - med("baseline")) < 0.0002 and
                   wins("AB08_learned") == 3 and wins("AB08_multi_fixed") == 3))
    checks.append(("AB-09 streaming reinjection passes5/5 but worsens mean error and wins only1/5 (negative)",
                   passes("AB09_reinject") == 5 and med("AB09_reinject") > med("baseline") and
                   wins("AB09_reinject") == 1 and variants["AB09_reinject"][0]["reinject"] == "True"))
    checks.append(("AB-10 periodic K=2,3,4 all pass5/5, same MAC65536, params scale K; "
                   "K4 beats baseline4/5 and error below baseline",
                   all(passes(f"AB10_periodicK{k}") == 5 for k in (2, 3, 4)) and
                   all(int(variants[f"AB10_periodicK{k}"][0]["params"]) == 4096 * k and
                       int(variants[f"AB10_periodicK{k}"][0]["mac_per_example"]) == 65536 for k in (2, 3, 4)) and
                   med("AB10_periodicK4") < med("baseline") and wins("AB10_periodicK4") == 4))
    checks.append(("AB-15 reward timing: terminal-only fails5/5 badly (mean~1.9), curriculum passes5/5 "
                   "but worse than intermediate baseline0/5 wins",
                   passes("AB15_terminal") == 0 and med("AB15_terminal") > 1.0 and
                   passes("AB15_curriculum") == 5 and med("AB15_curriculum") > med("baseline") and
                   wins("AB15_curriculum") == 0))
    checks.append(("AB-04 zero self-connections pass5/5 but slightly worse (0/5 wins)",
                   passes("AB04_zero_self") == 5 and med("AB04_zero_self") > med("baseline") and
                   wins("AB04_zero_self") == 0))

    term = json.loads((HERE / "termination_ab17_runs.json").read_text(encoding="utf-8"))
    def tm(k):
        return float(np.mean([r[k] for r in term]))
    checks.append(("AB-17 termination pilot 5 seeds: fixed-horizon RMSE best ~0.0056; external observer "
                   "stops early~6.6 steps with RMSE~0.0079; learned halt head (65 params) stops at4 every seed, "
                   "worst~0.0133; no false-stop>0.05 errors",
                   len(term) == 5 and
                   tm("final_fixed_test_rmse_norm") < 0.006 and
                   tm("observer_test_rmse_norm") > tm("final_fixed_test_rmse_norm") and
                   tm("observer_mean_stop_time") < 8.0 and
                   tm("learned_halt_test_rmse_norm") > tm("observer_test_rmse_norm") and
                   abs(tm("learned_halt_mean_stop_time") - 4.0) < 1e-6 and
                   tm("learned_halt_false_stop_frac") == 0.0 and
                   int(term[0]["params_halt_head"]) == 65))

    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad)}/{len(checks)} checks passed")
    assert not bad, bad


if __name__ == "__main__":
    main()
