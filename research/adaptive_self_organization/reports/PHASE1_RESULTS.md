# ARC-AOS Phase 1 v1 exploration — frozen result

Date: 2026-12-16 (Asia/Tokyo). Protocol: [`../preregistration/PHASE1_V1.md`](../preregistration/PHASE1_V1.md), config [`../configs/phase1_v1.json`](../configs/phase1_v1.json), pre-run manifest [`../experiments/phase_01_exploration/phase1_manifest.json`](../experiments/phase_01_exploration/phase1_manifest.json).

## 1. Verdict

**Exploratory gate: FAIL. Eligible cells: 0/12. Selected cell: none.**
Fresh 8-seed confirmation (40 runs) and 20-seed major confirmation (100 runs) were therefore **NOT_RUN**. No threshold or selection rule was changed after outcomes. Phase 2 is not authorized by this result.

All 180 preregistered exploration runs completed normally (180 `ok`, 0 numerical failures, 0 infrastructure failures), each through the fixed 6,000-update cap with 27 scheduled checks and 4,860 saved checkpoints. The exploration itself is valid and informative; the failure is the preregistered cost gate, not numerical instability.

The result separates two claims:

- **Optimization/quality:** learned activation corrections help acquisition and final quality on the hard nonpolynomial family. A2 passed the validation gate and final validation/test quality in 36/36 runs; A1 in 34/36; A0, A3 and A4 in 27/36 each. A2 additionally reached the first gate earlier in update units in many cells.
- **Realized computation cost:** under the preregistered NumPy/CPU implementation, A2 was **never** certified cheaper than A0 or A4 in any of the 36 paired comparisons per comparator (0/36 certified cheaper pairs against each). Its per-step function-evaluation overhead overwhelmed the update-count savings. This is not evidence of a CPU-efficiency gain, circuit sharing, or superiority to the original ARC or to Transformer baselines.

## 2. Primary gate table

Event = first scheduled validation checkpoint with all three output NMSEs <= 0.01. Baselines that did not pass by update 6,000 are administratively censored and shown as update lower bound 6,000, not as hitting at 6,000. Ratios are conservative upper bounds computed by the frozen `phase1_analyze.py`; means/medians use paired ratios, never ratios of marginal medians.

| Cell | A2 hits / final val pass | Baseline median update LB (A0 / A4) | Censored runs (A0 / A4) | Median paired ratio UB vs A0 | vs A4 | Certified cheaper pairs (A0 / A4) | Eligible |
|---|---:|---|---:|---:|---:|---:|---|
| N14 polynomial | 3/3 | 2250 / 2250 | 0 / 0 | 3.477 | 3.477 | 0 / 0 | FAIL |
| N14 nonpolynomial | 3/3 | 6000 / 6000 | 3 / 3 | 1.816 | 1.576 | 0 / 0 | FAIL |
| N14 recurrent | 3/3 | 250 / 500 | 0 / 0 | 9.800 | 4.900 | 0 / 0 | FAIL |
| N14 mixed | 3/3 | 2750 / 2000 | 0 / 0 | 2.586 | 3.488 | 0 / 0 | FAIL |
| N28 polynomial | 3/3 | 2000 / 2000 | 0 / 0 | 4.980 | 4.604 | 0 / 0 | FAIL |
| N28 nonpolynomial | 3/3 | 6000 / 6000 | 3 / 3 | 2.491 | 2.320 | 0 / 0 | FAIL |
| N28 recurrent | 3/3 | 250 / 100 | 0 / 0 | 14.857 | 20.800 | 0 / 0 | FAIL |
| N28 mixed | 3/3 | 2000 / 2000 | 0 / 0 | 4.217 | 4.473 | 0 / 0 | FAIL |
| N56 polynomial | 3/3 | 1750 / 1750 | 0 / 0 | 7.061 | 5.869 | 0 / 0 | FAIL |
| N56 nonpolynomial | 3/3 | 6000 / 6000 | 3 / 3 | 2.899 | 2.651 | 0 / 0 | FAIL |
| N56 recurrent | 3/3 | 100 / 250 | 0 / 0 | 19.429 | 9.067 | 0 / 0 | FAIL |
| N56 mixed | 3/3 | 1750 / 1750 | 0 / 0 | 9.442 | 9.566 | 0 / 0 | FAIL |

No cell met the required conjunction (A2 3/3 gates + final validation pass, both baseline median update lower bounds >= 2000, >= 2/3 certified cheaper pairs against each comparator, median paired ratio <= 0.70 against each comparator). In the three nonpolynomial cells the hard filter on baseline median update passed (all baselines censored), but the cost-ratio and certified-pair conditions failed by large margins; elsewhere the update filter or cost/win conditions also failed. The full 12-candidate table and conditions are in [`../experiments/phase_01_exploration/selection.json`](../experiments/phase_01_exploration/selection.json) and [`analysis.json`](../experiments/phase_01_exploration/analysis.json).

## 3. Method outcomes

| Method | Runs | Completed ok | First validation hit | Admin censored | Final validation pass | Final test pass |
|---|---:|---:|---:|---:|---:|---:|
| A0 original | 36 | 36 | 27 | 9 | 27 | 27 |
| A1 shared learned correction | 36 | 36 | 34 | 2 | 34 | 34 |
| A2 per-neuron learned correction | 36 | 36 | 36 | 0 | 36 | 36 |
| A3 fixed random heterogeneity | 36 | 36 | 27 | 9 | 27 | 27 |
| A4 matched-parameter original | 36 | 36 | 27 | 9 | 27 | 27 |

- Final test is evaluated only at the final checkpoint and is a final-quality safeguard, not verification of the earlier first-hit checkpoint's held-out quality.
- 8 runs lost the validation gate at some later scheduled check after first hitting it, then were passing again at the final check (transient validation-threshold crossing/rebound). These are retained in `lost_gate_after_hit` and in the full histories.
- The three nonpolynomial cells account for all 9 baseline censored runs each for A0 and A4: none of their 9 runs per baseline passed validation by update 6,000. A2 passed all 9 nonpolynomial runs (first hits at 1,250–3,250 updates) and all 9 final test checks; A1 passed 7/9 nonpolynomial runs (two N14 seeds censored; third hit at 4,250). A3 remained censored on all 9 nonpolynomial runs, despite having per-neuron fixed random corrections, so heterogeneity alone did not reproduce the learned-correction effect.

## 4. Update savings versus measured CPU

The table below uses per-run final CPU (including the complete 6,000-update trajectory, scheduled checks and final test/records; see the timing definition in the frozen protocol). `X` means administratively censored (no validation gate through 6,000). A2 full CPU ratio to A0 is the median of paired ratios.

| Cell | A0 hit updates | A4 hit updates | A2 hit updates | A0 full CPU (s) | A4 full CPU (s) | A2 full CPU (s) | A2/A0 full CPU | A2 hit CPU range (s) | A0/A4 full CPU range (s) |
|---|---|---|---|---:|---:|---:|---:|---|---|
| N14 polynomial | 2250/2000/2250 | 2000/2250/2250 | 1000/1500/1250 | 1.81 | 1.84 | 9.89 | 5.46 | 2.05–2.70 | 1.72–1.91 |
| N14 nonpolynomial | X/X/X | X/X/X | 1750/3250/2000 | 1.95 | 2.16 | 10.23 | 5.24 | 3.22–5.56 | 1.92–2.25 |
| N14 recurrent | 250/250/250 | 500/500/250 | 250/250/250 | 1.55 | 1.72 | 9.77 | 6.31 | 0.75–0.78 | 1.47–1.75 |
| N14 mixed | 3500/2000/2750 | 2000/2000/2000 | 1250/1500/1250 | 1.92 | 1.98 | 9.89 | 5.15 | 2.34–2.73 | 1.91–2.09 |
| N28 polynomial | 2000/1750/2750 | 2000/2000/2000 | 1000/1000/1250 | 2.31 | 2.58 | 19.12 | 8.27 | 3.81–4.48 | 2.27–2.66 |
| N28 nonpolynomial | X/X/X | X/X/X | 1750/1750/1750 | 2.50 | 2.73 | 19.17 | 7.67 | 6.20–6.42 | 2.48–2.80 |
| N28 recurrent | 250/250/250 | 100/100/250 | 250/250/250 | 2.11 | 2.23 | 18.73 | 8.88 | 1.52–1.62 | 2.02–2.25 |
| N28 mixed | 2000/2000/2500 | 2000/2000/2000 | 1000/1000/1000 | 2.44 | 2.70 | 19.03 | 7.81 | 3.72–3.95 | 2.41–2.84 |
| N56 polynomial | 1750/1750/2000 | 1750/2000/1750 | 750/1250/1250 | 3.66 | 4.16 | 38.14 | 10.43 | 6.38–9.08 | 3.39–4.20 |
| N56 nonpolynomial | X/X/X | X/X/X | 1750/1250/1500 | 4.17 | 4.56 | 40.81 | 9.78 | 10.11–13.81 | 4.02–4.77 |
| N56 recurrent | 100/100/250 | 250/250/100 | 100/100/250 | 3.22 | 3.64 | 39.09 | 12.15 | 2.12–3.30 | 3.19–3.64 |
| N56 mixed | 1750/1750/1750 | 1750/1750/1750 | 1750/1500/1500 | 4.11 | 4.23 | 40.12 | 9.76 | 11.34–13.08 | 4.09–4.41 |

Key cost facts:

- Across all 36 A2 runs, the median paired full-run CPU ratio is **7.94× A0** (range 5.12–12.15) and **7.33× A4** (range 4.56–10.88). A1 has similar overhead (median 8.19× A0, 7.58× A4), indicating the cost is dominated by the compact-spline adaptive engine, not only per-neuron coefficient count.
- In the hardest nonpolynomial cells, where A2's update savings are largest relative to censored baselines, **every A2 first-hit CPU exceeds the full 6,000-update CPU of both corresponding baselines** (A2 hit CPU / baseline full CPU median 2.44×, range 1.50–3.44×). The update savings are real but smaller than the per-step cost multiplier.
- In easier cells (recurrent) baselines already hit at 100–500 updates, so A2 cannot save enough updates to compensate for even a modest per-step overhead; ratios are 4.9–20.8×.
- Total measured full-run process CPU across the 180 runs was 2,674.28 s; sum of per-run wall times was 2,751.16 s; elapsed wall span with 3 workers was 917.5 s. The exploratory campaign is a legitimate negative result for the cost hypothesis under this implementation.

## 5. Preserved diagnostics and numerical stability

All 180 runs and all 4,860 scheduled checkpoints were finite; there were no numerical failures, no gradient/loss nonfinite events, and all final train/validation/test records exist. Diagnostics on the fixed 32 validation examples (never used as training signals):

- **Basis-domain occupancy:** the spline correction has support inside [-3, 3]. Across scheduled checkpoints, minimum fraction of diagnostic preactivations inside [-3, 3] was 0.99572 for A0, 1.00000 for A1, 0.99860 for A2, 0.99953 for A3, 0.99748 for A4; inside [-1.5, 1.5] minimum fractions were 0.98112 / 0.99302 / 0.99098 / 0.98940 / 0.98553 respectively. Thus preactivations were overwhelmingly inside the support; A2 did not fail because its states wandered far outside the spline domain.
- **Activation slope shape:** A2 introduced limited negative-slope regions (maximum slope-negative fraction over checkpoints 0.0312, final nonpolynomial 0.32–3.09% across seeds; A1 up to 0.1177 overall). A0/A4 have nonnegative original-activation slopes. Slope magnitudes stayed bounded (A2 global slope min/max over all checkpoints -2.398 / 2.573). These are diagnostics, not monotonicity constraints; the frozen protocol deliberately did not project coefficients.
- **State/coefficient scale:** maximum absolute state over A2 checkpoints was 1.326; maximum coefficient L2 total 5.794 (per-row max 3.96). For nonpolynomial A2, coefficient L2 grew from 0 at init to roughly 2.87–4.43 by first hit and 4.45–5.79 by final check, with no divergence.
- **Active basis:** under the fixed 32-row probe, basis activity is concentrated in the compact spline functions nearest the typical state range (final A2 median per-coefficient active fractions: polynomial [0, .0024, .4981, 1, 1, .5011, .0017, 0]; nonpolynomial [.0032, .0425, .5070, .9975, .9963, .4901, .0353, .0018]; recurrent [0, 0, .4907, 1, 1, .5032, 0, 0]; mixed [.0009, .0084, .5024, .9996, .9991, .4948, .0037, .0004]). Outer basis functions are rarely active; this is descriptive occupancy, not evidence of circuit sharing.
- **Training stability:** all runs completed 6,000 updates under the same clipping rule; mean clip fractions were small (method medians around 0.05–0.06) and no run produced NaN/Inf. Transient gate loss after first hit occurred in 8 runs, all of which were again above the final validation/test thresholds at the final checkpoint. First-hit CPU remains the primary acquisition cost; final-checkpoint test does not retroactively certify first-hit test quality.

## 6. Independent verification and provenance

- Pre-run manifest: [`../experiments/phase_01_exploration/phase1_manifest.json`](../experiments/phase_01_exploration/phase1_manifest.json) freezes plan, config, engine, runner, verifier, audit reports and original `arc/core.py` hashes, plus the exploration dataset raw SHA256. Text hashes are canonical LF-normalized bytes; dataset is raw bytes.
- **v1 verifier FAIL is preserved verbatim** as [`verification_v1_fail.json`](../experiments/phase_01_exploration/verification_v1_fail.json) / [`verification_v1_fail.csv`](../experiments/phase_01_exploration/verification_v1_fail.csv). Its single failing check was `dataset_independent_regeneration`: the independent verifier evaluated polynomial target `0.5*u**3` while the runner used `0.5*u*u*u`, giving a maximum floating-point difference of 5.55e-17 (0.0 for the other families). No raw input draw, seed, checkpoint or model record was affected. No frozen source/data/config was changed to hide this.
- **v2 verifier PASS (15/15 checks)** is recorded in [`verification.json`](../experiments/phase_01_exploration/verification.json) / [`verification.csv`](../experiments/phase_01_exploration/verification.csv), produced by [`../../src/phase1_verify_v2.py`](../../src/phase1_verify_v2.py). v2 changes only the post-run check to compare independently regenerated targets with a predeclared FP64 rounding tolerance 1e-15 (raw draws still checked bit-exactly), while preserving every other v1 check. It verifies the complete 180-run grid, all 27 scheduled checks per run, every checkpoint's existence, initialization/shared-W/permutation-compatible A3 coefficient freezing, parameter counts, replay of final validation/test and first-hit validation metrics, original-core forward agreement for A0/A4, bookkeeping/timing monotonicity, and recomputation of the selection result (`FAIL`, no selected cell) against saved selection/analysis JSON.
- Published aggregate files: [`runs.csv`](../experiments/phase_01_exploration/runs.csv), [`histories.csv`](../experiments/phase_01_exploration/histories.csv) (4,860 scheduled rows), [`analysis.json`](../experiments/phase_01_exploration/analysis.json), [`selection.json`](../experiments/phase_01_exploration/selection.json), [`environment.json`](../experiments/phase_01_exploration/environment.json), and [`archive_manifest.csv`](../experiments/phase_01_exploration/archive_manifest.csv). The full 170 MB archive (4,860 `.npz` checkpoints, 180 run records, dataset, environment) remains external at `~/ARC_Library/ARC_AOS_phase1_v1`; `archive_manifest.csv` lists path, bytes and SHA256 for 5,042 files. The archive was not rewritten after verification, apart from this manifest read.

## 7. Interpretation and next research question

The preregistered cost hypothesis is **not supported** in this implementation: per-step adaptive function evaluation costs about 5–12× the original-core training step and exceeds any achieved update-count reduction, even on the hardest nonpolynomial family where learned corrections are clearly useful for reaching the validation gate. The result does support a narrower, non-cost claim: learned compact activation corrections (A1/A2) improve optimization and final quality on tasks where the original activation fails, while fixed random heterogeneity (A3) does not. A1 often approaches A2, so neuron-specific adaptation is not established as necessary; A2's parameter-count and gradient-geometry differences also remain confounders. No circuit-sharing, transfer, Phase 2, or Transformer comparison claim is made.

Per the preregistration's negative-result continuation, the only authorized next step is a **separately preregistered bounded diagnostic** of numerical stability, basis-domain occupancy, per-step cost decomposition and the dominance of function evaluation over step savings. It cannot change the frozen Phase 1 verdict or authorize Phase 2. Proposed concrete diagnostic questions: (i) decompose per-checkpoint CPU from existing histories into update-loop versus evaluation/checkpoint-serialization components, (ii) replay representative saved checkpoints to measure basis/spline, dense linear, backward and Adam costs separately, and (iii) evaluate whether any value of an ideal zero-basis-cost implementation could have met the 0.70 ratio gate given observed update counts. Those are implementation/diagnostic analyses; any future alternative implementation or method must be a new preregistered version with its own run counter, not a rescue of v1.

**Research question after this failure:** Can the same mathematical adaptive-activation method be implemented with a per-step CPU multiplier low enough that its observed update-count advantage on hard tasks yields lower realized CPU cost under the unchanged thresholds, or is the overhead fundamental to per-neuron spline evaluation in this dense synchronous setting? The answer requires the bounded cost diagnostic before any claim or new learning campaign.
