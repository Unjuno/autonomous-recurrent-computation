# H06/R05 circuit-sharing and strong movement-cost learning intervention v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered learning intervention study. Bounded new learning attempts
**18** (3 arms × 2 synthetic tasks × 3 fresh seeds); ledger 1,550 ->
**1,568/2,000** (remaining 432).

## Scope

Prior H04/H06 v1 tested a dense L1 wiring-cost reward μ=0.1 and H14c tested
zero-learning circuit interventions. This new study performs a structural
sharing intervention and a stronger movement-cost intervention with fresh
seeds, and measures both task quality and causal circuit diagnostics:
- `DENSE_BASELINE`: standard dense W14×14 K1 A2, task loss only.
- `SHARED_LOWRANK_R7`: W constrained to factorized U14×7 · V7×14 (rank ≤7,
  same W parameter count 196 as dense14×14; c14×8 unchanged; total308 params
  same as baseline; analytic MAC/ex 1,176 same). Trained end-to-end by chain
  rule; fresh optimizer; explicit shared low-rank transmission subspace.
- `MOVE_COST_MU05`: dense W14×14 plus stronger explicit wiring-mass reward
  `0.5 * mean|W|` added to task loss (μ=0.5 vs prior μ=0.1), same optimizer/
  clipping as baseline.

This is still a narrow operational probe of circuit sharing / movement-cost
proxies in a dense small ARC, not a solution to duplicated-vs-transported
information economics or specialist circuits; broad H06/R05 and H04/H14/R12
remain NOT_VERIFIED.

## Frozen design

- Fresh data seed `2026125200`; model seeds `2026125201..5203`; width14,
  horizon6, K1 A2 anchored spline, active outputs 2/4/6 (columns1,3,5),
  batch32, 6000 updates, Adam lr0.001, joint gradient norm clip1.0, CPU.
  Fresh dataset raw uniform[-1,1]² train2048/val512/test2048; two synthetic
  tasks: `polynomial` `[0.5u²,0.5uv,0.5u³]` and `nonpolynomial`
  `[0.5sin(πu),0.5|v|,0.5u/(1+v²)]`; raw SHA256 in pre-run manifest.
- Initialization: dense arms use QR orthogonal W from seed; low-rank arm takes
  truncated rank-7 SVD of that same orthogonal initial W (`U=U_s[:,:7]*
  sqrt(S[:7])`, `V=sqrt(S[:7])[:,None]*Vt[:7,:]`) so initial W_eff is the best
  rank-7 approximation of baseline's W0; c initialized zeros. Low-rank gradient:
  `gU = gW_eff @ V.T`, `gV = U.T @ gW_eff`; Adam state on U,V,c.
- Final diagnostics on frozen validation512 (post-training, zero extra
  learning) using hidden coords0..11/readout12,13 as H14c:
  `w_l1_mass=mean|W_eff|`; `effective_rank_w = exp(entropy(singular_values²
  normalized))`; neuron state-ablation `effective_neurons`; temporal-boundary
  knockout `effective_temporal_paths`; multi-output neuron-profile
  `output_profile_overlap_mean` and `shared_neurons_count` (1% threshold in
  ≥2 outputs). All diagnostics stored in records/checkpoints; independent
  verifier replays quality and all diagnostics, hashes and verdicts.
- **Verdicts (fixed):**
  - `H06_LOWRANK_SHARING_SUPPORTED` iff SHARED_LOWRANK_R7 final test pass count
    >= DENSE_BASELINE pass count AND median final test mean NMSE <=
    `1.25 * BASELINE median + 1e-4` AND median `effective_rank_w` < BASELINE
    median AND median `effective_neurons` <= BASELINE median; else
    `H06_LOWRANK_SHARING_NOT_SUPPORTED`.
  - `H06_STRONG_MOVE_COST_SUPPORTED` iff MOVE_COST_MU05 final test pass count
    >= BASELINE pass count AND median `w_l1_mass` < BASELINE median AND median
    `effective_neurons` < BASELINE median AND median `effective_temporal_paths`
    < BASELINE median; else `H06_STRONG_MOVE_COST_NOT_SUPPORTED`.
  - Report all arms, tasks, paired comparisons, diagnostics, CPU; no thresholds
    changed after outcomes.

## Limits

Width14 K1 A2, two synthetic tasks, three fresh seeds, 6000 updates, one
low-rank rank7 and one stronger μ=0.5 setting, CPU/backend only. Effective
rank/effective neuron/temporal path/output overlap are causal proxies, not
full circuit discovery or movement/transport economics; low-rank W_eff still
executes as a 14×14 dense matrix at inference (factorized MAC count noted but
no inference speed claim). No specialist-circuit, basis, language, Transformer,
or final-target claim. Remaining 432/2000 attempts.

## Artifacts

`src/h06s_freeze.py`, `src/h06s_runner.py`, `src/h06s_archive_manifest.py`,
`src/h06s_verify.py`, config `configs/h06_sharing_intervention_v1.json`,
`experiments/h06_sharing_intervention_v1/`,
`reports/H06_SHARING_INTERVENTION_V1.md`.
