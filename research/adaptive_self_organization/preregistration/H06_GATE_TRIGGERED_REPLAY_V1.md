# H06/R05/R12 gate-triggered replay intensification v1: acquire the new task first, then protect the old one — preregistration

Status: fixed before training. Date 2026-12-18 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**15** (5 arms ×3 fresh seeds); prior cumulative ledger2,920 -> **2,935**
(no fixed cap).

## Scope

Replay protects old tasks but costs new-task acquisition (v12, v25: every
replay arm failed the frozen acquisition criterion; a 64-sample buffer already
suffices for protection, so the A/B tradeoff is the binding constraint).
This v1 tests a **closed-loop schedule**: keep replay off while TaskB's
validation gate is unmet (so B is acquired without dilution), then intensify
replay once B passes (so A is restored/protected). Compared with fixed replay
and no replay on the same circuit. Synthetic proxy only; no broad
H06/R05/R12/H16/final-target claim.

## Frozen model and protocol

- Fresh data seed `2026132100`; model seeds `2026132101..2103`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  TaskA order_easy `[0.5u,0.5v,0.25(u+v)]` at read steps2/4/6; TaskB static
  mixer `[[0.95,0.2,-0.1],[-0.2,0.9,0.25],[0.1,-0.25,1.0]]`.
- Plain ARC-style torch core width14, horizon6, fixed readout, task-channel
  input, 308-param (W,c); Phase1 TaskA 3,000 updates; Phase2 TaskB 2,500
  updates as 10 blocks ×250. At each Phase2 block start the TaskB validation
  mean NMSE is computed with the current weights; for gate arms the block's
  replay count is `r_high` iff that mean ≤ gate (0.01) else 0. Replay draws
  `r` TaskA minibatches per update from the full A train set and averages with
  the TaskB gradient as in v12/v25. Adam lr0.001, batch32, clip1.0, gate
  all3 outputs NMSE≤0.01 per task, CPU single thread per run (9 parallel
  workers).
- Arms (5×3=15): `NO_REPLAY` (reference), `REPLAY_R1` (fixed, primary
  reference), `GATE_R1`, `GATE_R4`, `GATE_R8` (r_high 1/4/8 after B gate).
- Records: final A/B val/test NMSE/pass/means, combined, both pass, per-block
  replay decisions, diagnostics, checkpoints, CPU.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: A/B test pass counts, both pass, medians A/B/
  combined test means, mean replay-on block fraction, cosAB, overlap,
  effective neurons, CPU.
- For each arm vs `REPLAY_R1`: `retention_improved` iff A median < R1 A AND
  A pass≥ R1; `acquisition_preserved` iff B median ≤ R1 B AND B pass≥ R1;
  `composite_improved` iff both-pass≥ R1 AND combined < R1; `arm_supported`
  iff all three. Verdicts `H06RG_{ARM}_SUPPORTED`/`_NOT_SUPPORTED`.
- `H06_GATE_TRIGGERED_REPLAY_V1_SUPPORTED` iff at least one `GATE_*` arm is
  supported. Report `H06_GATE_ANY_SUPPORTED`/`_NONE_SUPPORTED`; descriptive
  comparison vs `NO_REPLAY` in the summary. No threshold changes after
  outcomes.

## Limits

Synthetic shared-basis order_easy/static two-task quadratic proxy, plain torch
core width14 horizon6 308 params, 5,500 updates per run, 5 arms×3 fresh seeds,
9 parallel CPU workers, probe-state MDP; gate evaluated at block starts only;
verifier replays evaluation episodes and diagnostics only (not the closed-loop
block decisions? it does replay the recorded decisions and recomputes them);
stored-data replay assumed free; single-neuron ablation/boundary and one-point
gradient diagnostics only; no full circuit equivalence, cumulative-capability
proof, language/KV-cache/scaled architecture, biological validation or
economic movement cost; broad H06/R05/R12/H16/final-target claim
NOT_VERIFIED.

## Artifacts

`src/h06rg_freeze.py`, `src/h06rg_runner.py`,
`src/h06rg_archive_manifest.py`, `src/h06rg_verify.py`,
config `configs/h06_gate_triggered_replay_v1.json`,
`experiments/h06_gate_triggered_replay_v1/`,
`reports/H06_GATE_TRIGGERED_REPLAY_V1.md`.
