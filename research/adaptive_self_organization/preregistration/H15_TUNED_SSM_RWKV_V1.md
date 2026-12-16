# H15/R16/R17 tuned SSM/RWKV-style multi-task pilot v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **60** (10 models ×
2 synthetic tasks × 3 fresh seeds); ledger 1,676 -> **1,736/2,000** (remaining
264).

## Scope

Prior `h15_extra_arch_v1` compared untuned minimal selective-SSM and
RWKV-style baselines on one task; both failed gates. This study applies a
4-point validation-selected LR grid to those two minimal architectures on two
synthetic tasks and compares against ARC widths14/28. Still one hidden size
(d=16), two synthetic tasks, tiny minimal architectures (not full
Mamba/RWKV blocks); not a broad modern-architecture/scaling-law or
language/final-target verification.

## Frozen design

- Fresh data seed `2026125700`; fresh model seeds `2026125701..5703`; raw
  uniform[-1,1]^2 train2048/val512/test2048; tasks polynomial
  `[0.5u²,0.5uv,0.5u³]` and nonpolynomial
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; horizon6, active outputs2/4/6, batch32,
  6000 updates, clip1.0, gate all-output NMSE<=0.01, CPU single thread.
- Models (10×2×3=60 runs):
  - `ARC_N14`, `ARC_N28`: K1 A2 widths14/28, Adam lr0.001, params308/1008,
    analytic MAC/ex1,176/4,704.
  - `SSM_D16_LR{0003,0010,0030,0100}`: existing `SelectiveSSMBaseline`
    (d16, horizon6, `h15_extra_models.py`; params113, analytic MAC/ex720)
    Adam lr {0.0003,0.001,0.003,0.01}.
  - `RWKV_D16_LR{0003,0010,0030,0100}`: existing `GatedDecayRNNBaseline`
    (minimal RWKV-style gated decay d16; params129, analytic MAC/ex720)
    Adam lr {0.0003,0.001,0.003,0.01}.
- Pre-run manifest hashes prereg/config/scripts/unchanged model/kernel files
  and fresh dataset; checkpoints/records external with archive manifest;
  independent verifier replays all 60 checkpoints, params/MAC, metrics,
  selection/verdicts/ledger.
- **Validation-only LR selection per task and architecture family:** among the
  four LR candidates choose highest final validation pass count (n/3), then
  lower median final validation mean NMSE, then fixed config order LR0003,
  LR0010, LR0030, LR0100. Test data never used for selection.
- **Verdicts (fixed):** for each family B in {SSM,RWKV} and each task compare
  ARC_N28 vs validation-selected B: quality true iff ARC_N28 test pass count
  >= B pass count AND ARC median final mean test NMSE <= B median; param/MAC
  efficiency true iff quality AND ARC params <= B params AND ARC analytic
  MAC/ex <= B MAC/ex. `H15_TUNED_<B>_ARC_QUALITY_SUPPORTED` iff quality true
  on both tasks; same for `_PARAM_MAC_EFFICIENCY_SUPPORTED`; else
  NOT_SUPPORTED. Overall `H15_TUNED_SSMRWKV_ARC_QUALITY_SUPPORTED` iff both
  families quality supported on both tasks;
  `H15_TUNED_SSMRWKV_ARC_PARAM_MAC_EFFICIENCY_SUPPORTED` iff both param/MAC
  supported on both tasks; else NOT_SUPPORTED. Report all LR candidates,
  selections, per-task/seed metrics and CPU; no thresholds changed after
  outcomes.

## Limits

Two synthetic tasks, 3 fresh seeds, 6000 updates, one d16 hidden size per
minimal SSM/RWKV-style recurrence, 4-point LR grid, ARC widths14/28 only,
CPU/NumPy-vs-PyTorch timing confounded. Minimal baselines omit full
Mamba/RWKV convolutions/MLP/chunking; no Transformer/multi-width scaling/
language/KV-cache/theorem or broad H15/R16/R17/final-target claim. Remaining
264/2000 attempts.

## Artifacts

`src/h15tsr_freeze.py`, `src/h15tsr_runner.py`,
`src/h15tsr_archive_manifest.py`, `src/h15tsr_verify.py`,
config `configs/h15_tuned_ssm_rwkv_v1.json`,
`experiments/h15_tuned_ssm_rwkv_v1/`,
`reports/H15_TUNED_SSM_RWKV_V1.md`.
