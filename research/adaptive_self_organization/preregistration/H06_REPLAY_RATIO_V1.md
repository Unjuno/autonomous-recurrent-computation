# H06/R05/R12 replay-ratio sweep and RL over per-block replay ratio v1 (test of first-principles prediction P2) — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,681 -> **2,696**
(no fixed cap).

## Scope (first-principles note P2, `notes/FIRST_PRINCIPLES_2026_12_18.md`)

P2: replay ratio should act monotonically - higher old-task replay weight
improves old-task retention but dilutes new-task acquisition - so there is an
interior optimum. This v1 tests P2 on a two-task sequential protocol with a
fixed replay-ratio sweep r∈{0,1,2,4} and one RL arm choosing r per block among
{0,1,2,4}. Fresh data/seeds; synthetic proxy only; no broad H06/R05/R12/H16/
final-target claim.

## Frozen model and protocol

- Fresh data seed `2026130500`; model/policy seeds `2026130501..0503`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.95,0.2,-0.25],[-0.2,0.9,0.3],[0.25,-0.3,1.0]]`. Torch core width14,
  horizon6, fixed readout, task-channel input, plain ARC core (196-param W),
  Adam lr0.001, batch32, clip1.0, gate all3 outputs NMSE≤0.01 per task, CPU
  single thread per run (6 parallel workers).
- Protocol: Phase1 TaskA **3,000 updates** (plain), evaluate A. Phase2 TaskB
  **2,500 updates** as 10 blocks ×250. In Phase2, per update:
  `loss = (lossB + r*lossA)/(1+r)` where `r` old-task (TaskA) minibatches are
  drawn sequentially in addition to one TaskB minibatch; actions map
  `r∈{0,1,2,4}`.
- Arms (5×3=15): `NO_REPLAY` (r0, reference), `REPLAY_R1`, `REPLAY_R2`,
  `REPLAY_R4` (fixed r every Phase2 block); `REINFORCE` (policy chooses r per Phase2 block).
  Policy MLP7→32→32→4 on state
  `[log1p(qA),log1p(qB),block/blocks,prev_action_onehot4]`, Adam lr0.003,
  gamma0.95, entropy0.01, xavier; reward `log((J_before+1e-6)/(J_after+1e-6))`
  with `J=0.5(qA+qB)`; 50 meta-episodes/seed (`meta_seed=seed+100000+ep*101`,
  RNG `meta_seed+900000`); greedy eval on seed `seed`, RNG `seed+900000`.
- Final diagnostics (validation512): neuron profiles A/B, overlap, top4
  Jaccard, effective neurons, temporal paths, w_l1_mass, effective rank, and
  final gradient cos(gA,gB), smallest principal angle, proj(gB on U_A4).

## Frozen criteria and verdicts

- Summary per arm over3 seeds: Phase1 A pass count, final A/B test pass counts, both-task pass count, medians A/B/combined test means, cosAB, principal angle, overlap, effective neurons/paths, params, CPU.
- P2 tests on the fixed sweep:
  - `retention_monotone` iff median A(REPLAY_R1) ≥ A(REPLAY_R2) ≥ A(REPLAY_R4).
  - `acquisition_dilution_monotone` iff median B(REPLAY_R1) ≤ B(REPLAY_R2) ≤ B(REPLAY_R4).
  - `interior_optimum` iff combined(REPLAY_R2) < combined(REPLAY_R1) AND < combined(REPLAY_R4) AND < combined(NO_REPLAY).
  - `H06_P2_PREDICTION_SUPPORTED` iff retention_monotone AND acquisition_dilution_monotone AND interior_optimum.
- RL arm: `beats_{arm}` for each fixed arm (incl NO_REPLAY) iff RL task_test_pass_count ≥ fixed AND median combined < fixed; `RL_supported` iff beats all five? all four fixed. Verdict `H06_RL_REINFORCE_REPLAY_RATIO_SUPPORTED` iff RL_supported else `_NOT_SUPPORTED`.
- Overall `H06_REPLAY_RATIO_V1_SUPPORTED` iff P2 prediction supported; else `_NOT_SUPPORTED`. No threshold changes after outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch core width14 horizon6 196-param W, Phase1 3,000 + Phase2 10 blocks×250 =5,500 updates, ratio sweep {0,1,2,4}, 50 meta-episodes for the one RL seed set, 5 arms×3 fresh seeds, 6 parallel CPU workers, probe-state MDP; verifier replays evaluation episodes and diagnostics from checkpoints but not meta-training trajectories; stored-data replay assumed free; single-neuron ablation/boundary and one-point gradient diagnostics only; no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.

## Artifacts

`src/h06rt_freeze.py`, `src/h06rt_runner.py`,
`src/h06rt_archive_manifest.py`, `src/h06rt_verify.py`,
config `configs/h06_replay_ratio_v1.json`,
`experiments/h06_replay_ratio_v1/`,
`reports/H06_REPLAY_RATIO_V1.md`.
