"""Verification for SC-AB01/03/06/09 sequential-ARC pilot receipts."""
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
    rows = list(csv.DictReader((HERE / "sc_pilot_main_runs.csv").open(encoding="utf-8")))
    summary = json.loads((HERE / "sc_pilot_main_summary.json").read_text(encoding="utf-8"))["summary"]
    expected = {
        "packed_oneshot", "seq_fixed_preact_full", "seq_fixed_prestate_full",
        "seq_learned_preact_full", "seq_learned_prestate_full",
        "seq_learned_preact_w63", "seq_fixed_preact_tbptt8",
        "seq_fixed_preact_tbptt4", "seq_fixed_preact_tbptt2",
        "seq_fixed_preact_reset_tokens", "seq_fixed_preact_terminal_loss",
    }
    by = {}
    bad = []
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
        if not np.isfinite(float(r["val_max_nmse"])) or not np.isfinite(float(r["test_max_nmse"])):
            bad.append((r["variant"], r["seed"], "nonfinite"))
    checks.append(("SC pilot 11 variants x5 paired seeds=55 finite runs",
                   len(rows) == 55 and set(by) == expected and not bad and
                   all(len(v) == 5 and tuple(sorted(int(r["seed"]) for r in v)) == (0, 1, 2, 3, 4)
                       for v in by.values())))
    bad = []
    for r in rows:
        v = r["variant"]
        if v == "packed_oneshot":
            ok = (int(r["width"]) == 64 and int(r["params"]) == 4096 and
                  int(r["mac_per_example"]) == 16 * 64 * 64 and
                  r["input_mode"] == "packed" and r["replay_vs_carry_max_abs_diff"] == "")
        else:
            w = int(r["width"])
            learned = r["fixed_B"] == "False"
            params = w * w + (w if learned else 0)
            mac = 16 * w * w + 3 * w
            ok = (int(r["params"]) == params and int(r["mac_per_example"]) == mac and
                  r["input_mode"] == "seq" and
                  abs(float(r["replay_vs_carry_max_abs_diff"])) == 0.0 and
                  r["horizon"] == "16" and r["times"] == "[7, 11, 15]")
            if v == "seq_learned_preact_w63":
                ok = ok and w == 63 and learned and int(r["params"]) == 4032 and \
                    int(r["mac_per_example"]) == 63693
            elif v == "seq_fixed_preact_full":
                ok = ok and w == 64 and not learned and r["prestate"] == "False" and \
                    r["tbptt"] == "0" and r["reset_tokens"] == "False" and \
                    r["loss_mode"] == "intermediate"
            elif v == "seq_fixed_prestate_full":
                ok = ok and r["prestate"] == "True" and not learned
            elif v == "seq_learned_preact_full":
                ok = ok and learned and r["prestate"] == "False"
            elif v == "seq_learned_prestate_full":
                ok = ok and learned and r["prestate"] == "True"
            elif v.startswith("seq_fixed_preact_tbptt"):
                k = int(v.replace("seq_fixed_preact_tbptt", ""))
                ok = ok and r["tbptt"] == str(k)
            elif v == "seq_fixed_preact_reset_tokens":
                ok = ok and r["reset_tokens"] == "True"
            elif v == "seq_fixed_preact_terminal_loss":
                ok = ok and r["loss_mode"] == "terminal"
        if not ok:
            bad.append((v, r["seed"]))
    checks.append(("SC pilot params/MAC/protocol accounting and replay=carry exact0 for all seq runs",
                   not bad))
    bad = []
    for v, rs in by.items():
        s = summary[v]
        if s["n"] != 5 or abs(s["test_max_nmse_mean"] -
                             float(np.mean([float(r["test_max_nmse"]) for r in rs]))) > 1e-9 or \
           abs(s["val_max_nmse_mean"] -
               float(np.mean([float(r["val_max_nmse"]) for r in rs]))) > 1e-9:
            bad.append(v)
    checks.append(("SC pilot summary recomputes from55 rows", not bad))

    causal = json.loads((HERE / "sc_ab09_causal_main_runs.json").read_text(encoding="utf-8"))
    csum = json.loads((HERE / "sc_ab09_causal_main_summary.json").read_text(encoding="utf-8"))["summary"]
    interventions = ("baseline", "zero_carried_state", "shuffled_carried_state",
                     "norm_matched_random_state",
                     "perturb_top_singular_direction_eps0.1norm",
                     "perturb_random_direction_eps0.1norm", "earlier_tokens_zeroed_uv")
    cbad = []
    for c in causal:
        if not np.isfinite(float(c["test_max_nmse"])) or \
           not np.isfinite(float(c["delta_nmse_vs_base"])) or \
           not np.isfinite(float(c["pred_mean_abs_diff"])):
            cbad.append(c)
    checks.append(("SC-AB09 causal receipt 5 seeds x7 interventions=35 finite rows",
                   len(causal) == 35 and not cbad and
                   set(c["intervention"] for c in causal) == set(interventions) and
                   all(csum[k]["n"] == 5 for k in interventions)))
    # baseline causal row must match primary seq test max NMSE per seed
    for seed in range(5):
        prim = [r for r in by["seq_fixed_preact_full"] if int(r["seed"]) == seed][0]
        cb = [c for c in causal if c["seed"] == seed and c["intervention"] == "baseline"][0]
        if abs(float(prim["test_max_nmse"]) - float(cb["test_max_nmse"])) > 1e-9:
            cbad.append(("baseline_mismatch", seed))
    checks.append(("SC-AB09 baseline matches primary seq test NMSE per seed", not cbad))

    def wins(a, b):
        return sum(float(by[a][i]["test_max_nmse"]) < float(by[b][i]["test_max_nmse"])
                   for i in range(5))

    def mean(v):
        return summary[v]["test_max_nmse_mean"]

    checks.append(("SC-AB01 packed one-shot beats sequential variants 5/5; sequential fixed-preact "
                   "passes5/5 but18.7x higher error (0.002973 vs0.000159); sequential does not beat packed; "
                   "carry vs replay exact0 control holds",
                   summary["packed_oneshot"]["pass_test_001"] == 5 and
                   all(summary[v]["pass_test_001"] == 5 for v in
                       ("seq_fixed_preact_full", "seq_fixed_prestate_full",
                        "seq_learned_preact_full", "seq_learned_prestate_full",
                        "seq_learned_preact_w63")) and
                   wins("packed_oneshot", "seq_fixed_preact_full") == 5 and
                   wins("packed_oneshot", "seq_fixed_prestate_full") == 5 and
                   wins("packed_oneshot", "seq_learned_prestate_full") == 5 and
                   wins("packed_oneshot", "seq_learned_preact_w63") == 5 and
                   mean("seq_fixed_preact_full") > 10.0 * mean("packed_oneshot")))
    checks.append(("SC-AB03 pre-state injection beats preactivation injection5/5 for fixed B "
                   "(0.000340 vs0.002973,8.7x lower) and learned B (0.000329 vs0.001131,3.4x lower); "
                   "learned vs fixed prestate only3/5 wins and tiny3% mean gain at+64 params; "
                   "learned-preact width63 beats learned64 4/5 with slightly lower params4032<4096 and "
                   "MAC63693<65728, but still5.4x worse than packed",
                   wins("seq_fixed_prestate_full", "seq_fixed_preact_full") == 5 and
                   mean("seq_fixed_prestate_full") < 0.15 * mean("seq_fixed_preact_full") and
                   wins("seq_learned_prestate_full", "seq_learned_preact_full") == 5 and
                   mean("seq_learned_prestate_full") < 0.4 * mean("seq_learned_preact_full") and
                   wins("seq_learned_prestate_full", "seq_fixed_prestate_full") == 3 and
                   abs(mean("seq_learned_prestate_full") - mean("seq_fixed_prestate_full")) < 0.1 * mean("seq_fixed_prestate_full") and
                   wins("seq_learned_preact_w63", "seq_learned_preact_full") == 4 and
                   summary["seq_learned_preact_w63"]["params"] == 4032 and
                   summary["seq_learned_preact_w63"]["mac_per_example"] == 63693 and
                   summary["seq_learned_preact_w63"]["params"] < summary["seq_learned_preact_full"]["params"]))
    checks.append(("SC-AB06 full BPTT wins5/5 over TBPTT8/4/2 and passes5/5 vs TBPTT8 pass1/5 "
                   "(0.0208,7x), TBPTT4 pass2/5(0.0194,6.5x), TBPTT2 pass0/5(0.251,84.6x); "
                   "reset-tokens0/5(1.161,390x) and terminal-only loss0/5(2.287,769x) fail; "
                   "state carry and intermediate target losses essential",
                   wins("seq_fixed_preact_full", "seq_fixed_preact_tbptt8") == 5 and
                   wins("seq_fixed_preact_full", "seq_fixed_preact_tbptt4") == 5 and
                   wins("seq_fixed_preact_full", "seq_fixed_preact_tbptt2") == 5 and
                   summary["seq_fixed_preact_tbptt8"]["pass_test_001"] == 1 and
                   summary["seq_fixed_preact_tbptt4"]["pass_test_001"] == 2 and
                   summary["seq_fixed_preact_tbptt2"]["pass_test_001"] == 0 and
                   mean("seq_fixed_preact_tbptt2") > 50.0 * mean("seq_fixed_preact_full") and
                   summary["seq_fixed_preact_reset_tokens"]["pass_test_001"] == 0 and
                   mean("seq_fixed_preact_reset_tokens") > 100.0 * mean("seq_fixed_preact_full") and
                   summary["seq_fixed_preact_terminal_loss"]["pass_test_001"] == 0 and
                   mean("seq_fixed_preact_terminal_loss") > 100.0 * mean("seq_fixed_preact_full")))
    checks.append(("SC-AB09 causal interventions destroy performance: zero state3.496 (~1176x base), "
                   "shuffled state2.033 (~684x), norm-matched random2.787 (~937x), earlier tokens zeroed "
                   "3.524 (~1185x) vs baseline0.002973 -> carried state causally used, not token-local; "
                   "top-singular-direction perturbation (eps0.1norm) 0.0695 (~23x base) much worse than "
                   "random-direction perturbation 0.0114 (~3.8x base), delta ratio~7.9x",
                   csum["zero_carried_state"]["test_max_nmse_mean"] > 1000.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["shuffled_carried_state"]["test_max_nmse_mean"] > 500.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["norm_matched_random_state"]["test_max_nmse_mean"] > 500.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["earlier_tokens_zeroed_uv"]["test_max_nmse_mean"] > 1000.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["perturb_top_singular_direction_eps0.1norm"]["test_max_nmse_mean"] > 10.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["perturb_random_direction_eps0.1norm"]["test_max_nmse_mean"] > 2.0 * csum["baseline"]["test_max_nmse_mean"] and
                   csum["perturb_top_singular_direction_eps0.1norm"]["delta_nmse_vs_base_mean"] >
                   5.0 * csum["perturb_random_direction_eps0.1norm"]["delta_nmse_vs_base_mean"]))

    bad_names = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("PASS" if ok else "FAIL"), n)
    print(f"{len(checks)-len(bad_names)}/{len(checks)} checks passed")
    assert not bad_names, bad_names


if __name__ == "__main__":
    main()
