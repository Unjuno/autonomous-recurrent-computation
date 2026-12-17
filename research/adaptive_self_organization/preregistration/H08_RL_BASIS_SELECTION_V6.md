# H08/R07 RL-selected primitive pretraining from an unknown candidate pool, held-out composite acquisition, retention and neuron-profile reuse v6 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new learning attempts
**18** (6 arms ×3 fresh seeds); prior cumulative ledger2,414 -> **2,432**
(no fixed cap).

## Scope

Prior H08 studies hand-specified shared vs disjoint basis tasks; H08 RL v5
scheduled P1/P2/joint then fine-tuned P3 and was negative; R12 v3 used fixed
P1/P2 pretraining and found acquisition/retention/circuit tradeoffs. This v6
asks whether RL or fixed selection from an **unknown primitive candidate
pool** (2 useful quadratic-basis tasks P1/P2 + 2 cubic-basis distractor tasks
D1/D2) can select pretraining tasks that reduce acquisition cost of a new
held-out quadratic composite H, retain P1/P2, and show causal neuron-profile
reuse on a shared dense ARC core. Fresh data/seeds/tasks; synthetic proxy
only; no full unknown-primitive discovery proof, arbitrary basis recovery,
economic movement/build cost, language/KV-cache/scaled architecture or broad
H08/R07/H06/R12/final-target claim.

## Frozen tasks and model

- Fresh data seed `2026128900`; fresh model/policy seeds `2026128901..8903`.
  Raw uniform[-1,1]^2 split train2048, probe512, validation512, test2048.
  Quadratic basis `b=[0.5u²,0.5v²,0.5uv]`: useful P1 `b@U1`,
  P2 `b@U2`, held-out H `b@H` with
  `U1=[[1,.15,-.2],[-.15,1,.3],[.3,-.2,1]]`,
  `U2=[[.9,-.25,.35],[.25,.95,.15],[-.15,.3,1.05]]`,
  `H=[[.85,.3,-.15],[-.3,.9,.4],[.2,-.25,1]]`.
  Cubic distractor basis `c=[0.5u³,0.5v³,0.5u²v]`: D1 `c@V1`,
  D2 `c@V2` with `V1=[[1,.2,.1],[-.2,.9,.3],[.15,-.1,1]]`,
  `V2=[[.9,-.1,.3],[.2,1,-.2],[-.25,.15,1]]`. Targets active times `[1,3,5]`
  horizon6. Shared ARC width14 K1 A2 horizon6 task-channel input
  x[0]=.5u,x[1]=.5v,x[2+task_id]=.5 (P1=0,P2=1,D1=2,D2=3,H=4), fixed
  readout, params W196+C112=308, analytic MAC1176/example. Adam lr0.001,
  batch32,clip1,gate all three outputs NMSE≤0.01 per task, CPU single thread
  per run (9 parallel workers; per-run CPU timing). Dataset raw SHA256 in
  pre-run manifest.
- **Protocol:** (1) Pretraining: 10 blocks ×200 updates =2,000 updates from
  fresh init; each block selects one candidate task (action0=P1,1=P2,2=D1,
  3=D2) and applies its current-only gradient. Fixed schedules: `NO_PRETRAIN`
  reference (0 pretrain updates), `FIXED_ALTERNATE_USEFUL` actions
  [0,1]×5, `FIXED_ROUNDROBIN_ALL` actions [0,1,2,3,0,1,2,3,0,1]. RL arms
  REINFORCE/A2C/PPO select actions per block to maximize final held-out
  objective; state10 dims `[log1p(qP1),log1p(qP2),log1p(qD1),log1p(qD2),
  log1p(qH),block/blocks,prev_action_onehot4]` on probe split (probe q for all
  5 tasks), MLP10→32→32→4, Adam lr0.003,gamma0.95,entropy0.01,xavier; PPO
  episodes_per_update5,epochs4,clip0.2. (2) Fixed Stage2: acquire held-out H
  with equal-joint gradients over P1,P2,H for 12 blocks ×250 updates =3,000
  updates (Adam state kept; P1/P2 rehearsal). H validation gate evaluated at
  every block boundary; `first_gate_value` = first block×250 passing all
  three H validation outputs≤0.01, censored3001 if never.
- RL meta-training 50 episodes/seed: each episode from fresh init
  `meta_seed=seed+100000+ep*101`, RNG `meta_seed+900000`, runs Phase1 policy
  selection (10 blocks×200) then fixed Stage2 equal-joint (12×250) and computes
  terminal reward `log((J_initial+1e-6)/(J_final+1e-6))` where
  `J=(qP1+qP2+qH)/3` on probe split; pretrain transitions receive reward0
  except terminal reward on last pretrain transition with done=True; then policy
  update. Greedy eval on fresh init seed `seed`, RNG `seed+900000`.
- **Causal circuit diagnostics** at final weights on validation512 per task
  P1,P2,H: hidden-neuron j=0..11 state ablation across recurrence steps,
  validation NMSE change mean3 outputs, normalized positive impact profiles,
  `profile_overlap_P3_vs_P12` mean min-sum overlap of H profile with P1/P2
  profiles, `top4_jaccard_P3_vs_P12`, P1-vs-P2 diagnostics, effective neurons,
  w_l1_mass, effective rank W.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: median H first-gate value, gated/censored
  counts, H test pass count, P1/P2 test pass count (max6), all3 pass count,
  medians of P1/P2/H/combined test means, median profile overlap, top4
  Jaccard, effective neurons, w_l1_mass, action sequences, params/MAC, CPU.
- For each non-reference arm vs `NO_PRETRAIN_JOINT`:
  `acquisition_cost_reduced` iff median H first_gate_value < reference median
  AND H final test pass count ≥ reference; `old_tasks_retained` iff P1/P2
  final test pass count==6; `circuit_reuse_evidence` iff median overlap≥0.5
  AND top4 Jaccard≥0.25; `arm_supported` iff all three. Per-arm verdict
  `H08_{ARM}_BASIS_TRANSFER_SUPPORTED` iff arm_supported else
  `_NOT_SUPPORTED`. `H08_BASIS_TRANSFER_ANY_SUPPORTED` iff any non-reference
  arm supported; `H08_RL_BASIS_SELECTION_V6_SUPPORTED` iff at least one RL arm
  (REINFORCE/A2C/PPO) supported; else `_NOT_SUPPORTED`. No threshold changes.

## Limits

Synthetic two-useful/two-cubic-distractor candidate pool and held-out
quadratic composite, one width14 K1 A2 model308 params, pretrain10×200=2000
+Stage2 12×250=3000 updates, 50 meta-episodes per RL seed,3 fresh seeds,CPU
NumPy ARC vs PyTorch policy; single-neuron validation ablation proxy only;
verifier replays evaluation episodes+diagnostics from saved checkpoints but
not meta-training trajectories; no full primitive discovery/equivalence,
economic movement cost, language/KV-cache/scaled architecture/biological or
broad H08/R07/H06/R12/final-target claim.

## Artifacts

`src/h08bs_freeze.py`, `src/h08bs_runner.py`, `src/h08bs_archive_manifest.py`,
`src/h08bs_verify.py`, config `configs/h08_rl_basis_selection_v6.json`,
`experiments/h08_rl_basis_selection_v6/`,
`reports/H08_RL_BASIS_SELECTION_V6.md`.
