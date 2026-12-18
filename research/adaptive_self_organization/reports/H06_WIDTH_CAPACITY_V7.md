# H06/R05/R12 width capacity-vs-representation test v7 - result report

Date: 2026-12-19 (Asia/Tokyo). Prereg: `../preregistration/H06_WIDTH_CAPACITY_V7.md`; experiment: `../experiments/h06_width_capacity_v7/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_WIDTH_EFFECT_V1_NOT_SUPPORTED`** in the representation sense: `w56_better` true, `capacity_effect` true, `representation_effect` false ? the width-56 advantage is explained by active parameter count, not by the wider representation. Independent replay-based verifier v4 PASS 6/6 max diff 8.9e-16.

Six fresh seeds; ratio 2:1 arms W28 (reference), W56, W56_SUBSET28 (only a 28x28 W block and 28 c rows learnable; active parameters exactly W28's, total capacity W56's); three tasks A->B->C.

- Frozen tests: `H06_WIDTH_CAPACITY_EFFECT`, `H06_WIDTH_NO_REPRESENTATION_EFFECT`; overall `H06_WIDTH_EFFECT_V1_NOT_SUPPORTED`.
- Interpretation: width helps through capacity; a matched-active-count 56-dim state gives no measurable gain over 28. This resolves v6's capacity-consistent caveat toward capacity. The remaining open question - why all-three gates are reached only in ratio-scheduled arms - is not addressed here. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- Verification: `h06g10_verify_v4.py` replay-based PASS 6/6 (max diff 8.9e-16); archive 37 files / 905,357 bytes; ledger 18 new, prior 3,089, cumulative 3,107.
