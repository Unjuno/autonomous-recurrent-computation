# ARC research list 01-10: verification against repository evidence

Date 2026-12-24. Source: the user's pasted priority list (Original ARC
architecture unchanged; inference efficiency over learning cost; evaluate
total compute cost; never confuse accuracy with speed; reject changes that
destroy existing functions). Broad claims remain NOT_VERIFIED.

| # | Item | Evidence in repo | Status |
|---|---|---|---|
| 01 | Numerical-computation foundation | `research/parallel_superposition/RESIDUAL_PILOT.md` (commit 746b164): external residual correction cut numerical MSE ratio to ~4e-8 (fp32) at time ratio .28-.42, but the correction arms added ~200 ms fit and worsened task error on S -> **pilot verdict FAIL**. Phase-0 numerical verification (49 checks) and kernel checks PASS. | PARTIAL: correction helps numerically, total-cost verdict FAIL |
| 02 | Initial-condition optimization | `h06_*` series: init x order factorial (eta^2 init .45, interaction .49), init-scale play (narrow optimum alpha=1, .583 +/- .382), orthogonal-init is best; W0 spectrum not predictive. | PARTIAL (exploratory) |
| 03 | High-dimensional verification 14..896 | Width curves: capacity play w14-256 with normalized padding (K=8/16/32; 3-seed ladder w14 0.000, w28 0.000, w56 .750 +/- .216, w64 .833 +/- .072; seed-0 w112 .500, w128 .708 +/- .505, w224 1.000), w448/w896 at K=8 seed 0 both 1.000 (`arc_world_v20_w448_K8_s0.json`, `w896...json`), step-loop width scaling w128-2,048 with saturation at 1,024 (lr 1e-3; lr 5e-4 20k seed0 2.196/2.013, seeds running). K=16/32 and multi-seed at w448/w896 not measured. | PARTIAL (multi-seed K<=64 to w256; K=8 seed0 to w896; step-loop to w2048) |
| 04 | Learning-method optimization | `research/shared_io_folding/summary_paired.csv` (verified): paired seeds, both signs, n=20 each - GN passes 20/20 vs Adam 2/20, GN better on 20/20, max-NMSE ratio median 6.0e-5 (positive sign) / 1.2e-4 (negative), paired-difference 95% intervals entirely negative. Here: NLL objective, cosine, warmup (neutral), inner-step rule, orthogonal projection (harmful). | PARTIAL: GN strongly favored on its small task |
| 05 | Automatic function extraction | Neuron-ablation profiles and causal interventions (`h06_*`, `r12_circuit_reuse_v2`) - proxies only. New compliant-model ablation (`item05_ablation.py`, saved w130 checkpoint): base val NMSE .8294, effective neurons 47.4 of 130, top-10 importance fraction .485, top neurons [12,13,66,113,26,...] (12/13 = the fixed readout pair). | NOT_VERIFIED (proxy) |
| 06 | Specialized-model generation | Partial sharing v2 narrowly supported; ARC-LM distillation (derived series) beats its teacher. New compliant distillation (`item06_distill.py`): teacher 69,680 params (val token .3046 / bpc 4.538) -> rank-16 student 10,400 params (6.7x compression) retains 88.5% token accuracy (.2695) but bpc degrades to 6.646. | PARTIAL: compression works for discrete accuracy, likelihood degrades |
| 07 | Self-correction mechanism | Residual correction (FAIL on cost); gate-triggered replay (two-task-specific). | NOT_VERIFIED |
| 08 | Separation-threshold optimization | Low-rank sharing NOT_SUPPORTED; width-capacity effect supported. Measured: partial sharing v2 R2 median NMSE ratio .8077 (params 420 vs 616, wiring 62.18 vs 92.13) narrowly supported, R1/full fail quality, R4 fails the resource threshold; low-rank R7 NOT_SUPPORTED; strong move-cost NOT_SUPPORTED. The sharing decision has a narrow window around rank 2. | PARTIAL (negative) |
| 09 | Circuit reuse/generalization | `r12_cumulative_circuit_reuse_v3` NOT_SUPPORTED (no simultaneous cost+retention+circuit evidence); replay retention series: 2:1 replay passed all gates up to 6 tasks on all 6 seeds. Cumulative reuse of acquired circuits is not demonstrated; retention via data replay is. | PARTIAL |
| 10 | Physical-computing expansion | No hardware experiment in the repo. | BLOCKED: requires physical analog/optical/mixed-precision hardware that only the user can provide |

## Verified statement of the pilot handoff

`RESIDUAL_PILOT.md` (only in commit 746b164, not in the current tree) records:
verdict FAIL under the frozen criteria (median numerical MSE ratio <= .8,
worst task NMSE not worse, median time ratio <= 1.05 for both tasks). fp32
execution is both far more accurate and ~2.5-3.5x faster, while the
correction mechanisms themselves do not reduce operations and add fitting
time. Automatic extraction of computational functions is unverified.

## Local re-verification notes (2026-12-26)

- Item 03: verified per-seed files give w14 0.000, w28 0.000, w56 .750 +/- .216, w64 .833 +/- .072 (K=8); width_curve aggregate gives w64 K16 .333 +/- .201, w128 K16 .833 +/- .095, K32 .667 +/- .226, K8 .708 +/- .505, w256 K16 .875 +/- .217, K32 .948 +/- .048, K64 .672 +/- .225; w112 .500, w224 1.000, w448 1.000, w896 1.000 (single seed K=8). The w448/w896 JSON header `widths`/`limits` fields are stale boilerplate (16/32/64, 2,000 steps); row values and file names are authoritative, and `arc_world_v20.py` metadata was corrected for future runs.
- Item 04: `research/shared_io_folding/summary_paired.csv` gives sign 1/-1: n=20, gn_ok=20, adam_ok=2, gn_better=20, ratio median 6.016e-5 / 1.247e-4, paired deltas entirely negative - matches the row.
- Item 05: `item05_ablation.json` gives base_nmse_val .82940, effective_neurons 47.41, top10 fraction .4845, top neurons [12,13,66,113,26,23,73,71,125,123] - matches.
- Item 06: `item06_distill.json` gives teacher 69,680 -> student 10,400 params (6.7x), val token .3046 -> .2695 (retention .8847), bpc 4.5376 -> 6.6464 - matches.
- Item 07: `item07_selfcorrect.json` gives bit acc .6777 -> .5427 and token acc .3061 -> .1182 from pass 1 to pass 2 - matches; `improved_bit_acc` false.
- Item 08: `research/adaptive_self_organization/experiments/h06_partial_sharing_v2/analysis.json` gives PARTIAL_R2 median ratio 0.80773, params 420 vs baseline dedicated total 616, physical wiring 62.18 vs dedicated wiring abs median 92.13; PARTIAL_R2 only supported, R1/R4/FULL not supported - matches.
- Item 09: `experiments/r12_cumulative_circuit_reuse_v3/analysis.json` verdict overall `R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED` (all arms not supported) - matches. Replay retention claim source exists in the h06 replay study records.
- Item 01: `research/parallel_superposition/RESIDUAL_PILOT.md` exists in commit 746b164 but not in the current tree (confirmed by git), consistent with the note above. Item 10 remains BLOCKED on hardware.
- Step-loop 20MB enwik8 numbers in README were checked against JSON by `verify_new_results.py`: 41/41 checks passed (including the new lr 5e-4 20k s0 and w1024 5k s0 points); after adding w448/w896 file checks the script passes 46/46.
