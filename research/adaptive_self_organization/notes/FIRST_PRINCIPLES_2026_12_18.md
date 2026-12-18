# First-principles note 2026-12-18: the ARC circuit builds a *shared solution*, so retention needs compatibility, not separation

Status: research note, not a claim of verification. Evidence below is either
already independently verified in this repository or explicitly labeled
EXPLORATORY (zero-learning diagnostic on frozen checkpoints, not
preregistered, no archive).

## 1. What the circuit is

The ARC core is a fixed-state dense recurrence
`h_{t+1} = phi(h_t W^T) + P_c(z_t)`, with a fixed readout
`out_t = (h_t[12] - h_t[13])/sqrt(2)` at read steps, `W` shared across tasks
and a task channel in the input. Capacity is `O(width^2)` in one shared
matrix; there is no per-task module unless a study adds one.

## 2. Verified observations that constrain the theory

- A single task (including a time-dependent one) is learnable: `h16_sync_coupled_v7`
  Phase1-end TaskA gate 3/3 in every arm (median 6e-5 to 3e-4).
- Sequential learning then destroys it catastrophically: v7 final TaskA 0/3,
  forgetting factor 22,617–55,980x.
- Data replay is the only mechanism that restored old-task gates:
  `h16_sync_replay_v8/v9` (replay arms reach TaskA/TaskB gates 3/3 in several seeds).
- A same-capacity non-synchronous auxiliary matched or exceeded the sync
  gains (`h16_sync_replay_v9`): capacity explains the retention improvement.
- Latent JEPA alignment can rise while output-rule agreement worsens
  (`r11_rule_agreement_v1`, `h10_d4_jepa_rl_rule_v2`).
- RL schedulers mostly collapse to constant policies (many studies).

## 3. EXPLORATORY diagnostic: task gradients at final W are aligned, not orthogonal

Computed from the 15 frozen `h16_sync_replay_v9` checkpoints (zero new
learning; TaskA=order_easy, TaskB=static; per-task gradient of W via torch
autograd at final weights; top-4 left singular subspaces; CPU seconds):

| Arm | median cos(gA,gB) | median proj(gB on U_A4) | median proj(gA on U_B4) | median smallest principal angle |
|---|---:|---:|---:|---:|
| REPLAY_ONLY | +.118 | .746 | .734 | 13.0 deg |
| SYNC_REPLAY | +.172 | .819 | .792 | 17.5 deg |
| SYNC_TARGET_LOCK_REPLAY | +.297 | .785 | .786 | 24.2 deg |
| AUX_REPLAY_TRUE | +.417 | .824 | .797 | 15.9 deg |
| SYNC_BROKEN_REPLAY_TRUE | +.243 | .828 | .782 | 17.9 deg |

Interpretation: at the end of training the two tasks' gradients are
positively aligned and share most of their dominant 4-dimensional subspace
(proj ~.75–.82, smallest angles 13–24 deg). Tasks are NOT parameter-separated
by the task channel; they compete for the same top directions. The arm with
the best TaskA retention (AUX) has the highest alignment, not the lowest.

Caveat: these are gradients at one point (the final W), not loss-landscape
geometry; positive cosine with both losses low indicates a compatible shared
solution, while positive cosine with one loss high indicates one task dragging
the other. The diagnostic alone cannot separate the two, so it must be paired
with per-task losses.

## 4. First-principles hypothesis (falsifiable)

H: Catastrophic forgetting here is **subspace competition for a shared
solution**, not lack of a "task-specific module". Retention improves when
training drives the shared circuit to a point where both tasks are satisfied
in the shared subspace (compatible joint optimum), and degrades when one task
is optimized after the other (sequential overwrite). Under this hypothesis:

- P1: balanced joint multi-task training (both tasks in every batch) should
  reach both gates on most seeds, unlike sequential training.
- P2: replay ratio should act monotonically: higher old-task replay weight
  improves old-task retention but dilutes new-task acquisition (the observed
  C tradeoff), so there is an interior optimum.
- P3: gradient *separation* methods (freeze, gating, task-specific low-rank,
  phase sync) should help only insofar as they move the solution toward the
  joint optimum; capacity-matched controls should capture most gains when the
  bottleneck is capacity.
- P4: if cos(gA,gB) > 0 at the final point, conflict-projection (PCGrad-style)
  should not help; instead per-task gradient *balancing* (normalize magnitudes)
  should help, because the failure is magnitude domination, not sign conflict.

## 5. Where the current method may be "slightly wrong"

1. We have been comparing *architectural* add-ons (sync, gating, penalties)
   one at a time against a sequential baseline, instead of first establishing
   the **joint multi-task upper bound** for the same circuit and then asking
   which add-on approaches it under a sequential/replay budget.
2. The C-acquisition tradeoff is a *replay-budget* effect (fixed replay count1),
   not evidence that replay is wrong.
3. Synchronization tests were run on tasks the core could not learn, and then
   on tasks where the sync's only live channel was an extra linear path; the
   phase mechanism has never had a task where phase carries information AND
   the task is learnable.
4. RL was asked to choose among macro options with a terminal reward only;
   without dense reward or value bootstrapping it collapses to constants. The
   RL results say more about credit assignment than about the options.

## 6. Proposed next bounded experiments (each separately preregistered)

- v10: joint balanced multi-task baseline vs sequential (same circuit, same
  budget); measures the upper bound and per-task gradient alignment.
- v11: replay-ratio sweep r in {1,2,4} fixed plus an RL arm over r (dense
  per-block reward already implemented); tests P2 and whether RL beats the
  best fixed ratio.
- v12: gradient balancing (normalize per-task gradient norms) vs PCGrad
  projection vs plain average; tests P4 using the measured positive cosine.
- v13: capacity-matched injection-shape experiment for sync (rank-controlled
  projection vs oscillator) to close the sync-specificity question.

## 7. Honest boundary

None of P1–P4 is established yet. The note records a hypothesis and an
exploratory diagnostic; the repository's broad claims (H08/R07, H10/R11,
H11/R14/R15, H15/R16/R17, H06/R05, complete R12, H16/R18, final targets)
remain NOT_VERIFIED until separately preregistered and independently verified.
