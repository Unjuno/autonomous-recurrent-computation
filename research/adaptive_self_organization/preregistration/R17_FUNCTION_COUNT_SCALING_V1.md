# R17 function-count × width acquisition-scaling pilot v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded pilot under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**27** (3 widths ×3 function counts ×3 fresh seeds); prior cumulative ledger
2,162 -> **2,189** (no fixed cap).

## Scope

Prior R17/H15 scaling studies varied width across tasks but did not vary the
number of simultaneously acquired scalar computation functions K on a
width×function grid. This v1 measures fixed-state ARC width N=14/28/56 and
output-count K=1/2/3 on a hierarchical synthetic polynomial task, recording
first-validation-gate time (updates, censored if never), final test quality,
and descriptive width/function-count slopes. Narrow acquisition-scaling
proxy only; not a scaling law, sharing-rate/function-discovery theorem,
language/circuit/final-target claim.

## Frozen design

- Fresh data seed `2026127700`; fresh model seeds `2026127701..7703`. Raw
  inputs uniform[-1,1]^2: train2048, validation512, test2048. Base targets
  `[0.5u², 0.5uv, 0.5u³]`. For K=1/2/3, acquire the first K targets at active
  output times `[1]`, `[1,3]`, `[1,3,5]` respectively.
- Kernel `model_kernel_v1` K1 A2, horizon6, batch32, Adam lr0.001, gradient
  norm clip1.0, CPU single thread. Width N=14/28/56, params N²+8N
  (308/1008/3584), analytic dense MAC/example `horizon*N²=6*N²`
  =1,176/4,704/18,816; report params and analytic MAC. Initial W orthogonal
  from seed; c zeros. 6000 updates;
  validation evaluation every250 updates computing per-active-output NMSE.
- Gate: all K active validation outputs NMSE<=0.01. `first_gate_update` is the
  first multiple of250 at which validation gate passes (0 if initial, never
  observed -> censored value6001 for analysis); final validation/test pass iff
  all K outputs<=0.01. Final test evaluation at checkpoint after6000 updates.
- Pre-run manifest hashes prereg/config/scripts/kernel/core/dataset;
  checkpoints/records external with archive manifest; independent verifier
  replays all27 deterministic training trajectories from seeds/actions,
  compares checkpoints/final metrics/first-gate updates, recomputes summary,
  criteria, slopes, verdicts and ledger.

## Frozen criteria and verdicts

- Summary per width×K over3 seeds: final validation/test pass counts, median
  final test/val mean NMSE, median first-gate update value (censored=6001),
  gated count, censored count.
- `quality_all_configs` true iff all9 width×K configurations have final test
  pass count3/3.
- `function_count_monotone` true iff for each width N, median first-gate
  update value is nondecreasing across K=1→K2→K3
  (`median_K1 <= median_K2 <= median_K3`).
- Verdict `R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED` iff both criteria true;
  else `R17_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`.
- Descriptive slopes: for each K log(median first-gate value) vs log(params)
  across3 widths; for each width log(median first-gate value) vs log(K)
  across K=1..3; report ratios, censored runs, all final NMSE/pass data.
  No thresholds changed after outcomes.

## Limits

One hierarchical synthetic polynomial task (nested targets), one K1 A2 kernel
widths14/28/56, K1/2/3 outputs,3 fresh seeds,6000 updates, CPU only; time-to-
gate is validation-gate checkpoint resolution250 updates and censored at6000;
nested tasks differ in both output count and function identity; descriptive
3-point slopes cannot establish scaling laws or function-sharing-rate/
movement-cost/scaling theory. Broad R17/H15 and all final targets remain
NOT_VERIFIED.

## Artifacts

`src/h17f_freeze.py`, `src/h17f_runner.py`, `src/h17f_archive_manifest.py`,
`src/h17f_verify.py`, config `configs/r17_function_count_scaling_v1.json`,
`experiments/r17_function_count_scaling_v1/`,
`reports/R17_FUNCTION_COUNT_SCALING_V1.md`.
