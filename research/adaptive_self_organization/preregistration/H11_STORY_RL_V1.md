# H11/R14/R15 synthetic story-QA reasoning with reinforcement-learning policy optimization v1 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new experiment grid
**15 runs** (5 training algorithms ×3 fresh seeds); prior cumulative ledger
2,015 -> **2,030**.

## Scope and motivation

Prior `h11_story_qa_v2` (cross-entropy, fresh seeds) had selected Transformer
LR0030 achieve val1.000/test k8 .837 or .900 on2/3 seeds, while one seed failed
(val.455); ARC fixed-state failed. User directed exploration of reinforcement
learning methods as potentially higher-success training approaches. This v1
tests policy-gradient training on the same synthetic bAbI-like latest-location
story-QA task with fresh data/model seeds using one minimal Transformer size:
SUPERVISED_CE baseline vs REINFORCE, A2C, PPO from scratch, and CE-pretrain→A2C
hybrid. Still a synthetic13-token reasoning toy, not natural language/open
semantics or a scaled LLM.

## Frozen task and model

- Fresh data seed `2026127100`; fresh model seeds `2026127101..7103`.
  Deterministic NumPy generation: 13-token vocab (P0-P3=0..3, L0-L3=4..7,
  WENT=8, SEP=9, ASK=10, WHERE=11, END=12). Story k facts
  `[PERSON,WENT,PLACE,SEP]` latest visit overwrites, question
  `[ASK,PERSON_q,WHERE,END]` asks latest place of an appearing person; target
  4-way place class. Train k=4 (L20, 2048 rows), validation k=4 (L20, 512),
  test k=4/6/8 (L20/28/36, 1024 each). Raw dataset SHA256 in pre-run manifest.
- Model: new `StoryTransformerRL` wrapper using frozen
  `CausalTransformerValueLM` backbone (vocab13, 4 classes, d_model16, nhead2,
  ff32, nlayers2, relative bias max_rel8, learned-free/relative positional
  attention, no absolute embedding) plus value head Linear(16,1) for A2C/PPO/
  hybrid critic; parameters recorded exactly. 6000 updates, batch64, Adam
  lr0.003, gradient-norm clip1.0, CPU single thread. History/evaluation every
  500 updates.
- Five training arms ×3 fresh seeds=15 runs:
  1. `SUPERVISED_CE`: cross-entropy categorical loss to target class (baseline).
  2. `REINFORCE`: at each update sample action a~Categorical(logits), reward
     r=1[a==target]; advantage r−baseline with scalar baseline initialized0.25
     and updated EMA0.95 after each batch; loss `-mean(logp*(r-baseline)) -
     0.01*entropy`.
  3. `A2C`: contextual one-step bandit episode; sample action/reward as above;
     value V(s) from value head; TD target r, advantage `r - V.detach()`;
     actor loss `-mean(logp*adv) -0.01*entropy`; critic loss
     `0.5*mean((V-r)²)` with critic coef0.5.
  4. `PPO`: each update collects batch64 actions/rewards/old logp/old value
     under current policy, then performs2 epochs on the same batch with clipped
     ratio epsilon0.2, advantage `r-old_value.detach()`, critic coef0.5,
     entropy0.01, Adam lr0.003, clip grad1.0.
  5. `CE_A2C_HYBRID`: first1500 updates supervised cross-entropy, then4500
     updates A2C as defined above (same optimizer/Adam state continued; total
     6000 updates).
- Validation gate: final validation accuracy>=0.90 on all3 seeds for
  `LEARNED`. Per-arm `SUPPORTED` iff learned and median test accuracy meets
  k6/L28>=0.75 AND k8/L36>=0.70; else NOT_SUPPORTED/NOT_LEARNED.
- Primary RL-from-scratch verdict: `H11_STORY_RL_SCRATCH_SUPPORTED` iff at
  least one of REINFORCE/A2C/PPO is SUPPORTED; else
  `H11_STORY_RL_SCRATCH_NOT_SUPPORTED`. Overall study verdict
  `H11_STORY_RL_SUPPORTED` iff any of REINFORCE/A2C/PPO/CE_A2C_HYBRID is
  SUPPORTED; else `H11_STORY_RL_NOT_SUPPORTED`. Report all arms, per-seed
  accuracies, CE diagnostics, val histories, params and CPU; no threshold
  changes after outcomes.

## Limits

Synthetic13-token latest-location story-QA toy, 4 persons/places, trainL20/
testL20/28/36, one minimal2-layer Transformer size d16, 3 fresh seeds, 6000
updates, single lr0.003, batch64, policy-gradient algorithms one sample per
example per update, CPU only; not full PPO/GAE/RLHF, natural language,
open-domain semantics/reasoning, scaled LLM, wall-clock efficiency or broad
H11/R14/R15/final-target verification. No fixed learning cap per user
authorization.

## Artifacts

`src/h11_story_rl_model.py`, `src/h11srl_freeze.py`, `src/h11srl_runner.py`,
`src/h11srl_archive_manifest.py`, `src/h11srl_verify.py`, config
`configs/h11_story_rl_v1.json`, `experiments/h11_story_rl_v1/`,
`reports/H11_STORY_RL_V1.md`.
