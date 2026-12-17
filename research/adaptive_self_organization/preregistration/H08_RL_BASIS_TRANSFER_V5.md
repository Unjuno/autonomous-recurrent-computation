# H08/R07 RL-scheduled multi-task basis pretraining and held-out transfer v5 — preregistration

Status: fixed before training. Date 2026-12-17 Asia/Tokyo. New separately
preregistered bounded study under user-authorized no-fixed-cap phase (local PC
free; prior self-imposed2,000 cap superseded). Bounded new experiment grid
**18 runs** (6 arms ×3 fresh seeds); prior cumulative ledger2,060 -> **2,078**
(no fixed cap).

## Scope and motivation

Prior H08 v3 found narrow shared-vs-disjoint transfer but disjoint control was
not fully learned; v4 lengthened pretraining and added strict control validity
but disjoint Q still reached5/6 task passes, yielding confounded not-supported.
User directed exploring reinforcement-learning methods. This v5 applies
meta-RL task scheduling during multi-task pretraining on P_task1/P_task2:
actions choose P1-only, P2-only, or joint gradient each block; after
pretraining all trained models fine-tune on held-out P_task3. Compare fixed
joint, alternating, scratch, and REINFORCE/A2C/PPO-scheduled pretraining on
final held-out P_task3 quality and retention. Synthetic proxy only; broad
H08/R07 NOT_VERIFIED regardless.

## Frozen task, model, data

- Fresh data seed `2026127400`; fresh model/policy seeds `2026127401..7403`.
- Shared quadratic basis `b(u,v)=[0.5u²,0.5v²,0.5uv]`; fixed mixers
  M1=[[1,0,0.5],[0,1,0.5],[0.5,-0.5,1]],
  M2=[[1,0.5,0],[0.5,1,0.5],[0,-0.5,1]],
  M3=[[0.5,1,0],[0,0.5,1],[1,0,0.5]]. P_task1=M1, P_task2=M2 pretraining;
  held-out P_task3=M3 fine-tune. Raw uniform[-1,1]^2 train2048, probe512,
  validation512, test2048; raw dataset SHA256 in pre-run manifest.
- One ARC model W,c width14 K1 A2 horizon6, active times[1,3,5], batch32,
  Adam lr0.001, clip1.0, CPU single thread; task-channel input
  `x[:,2+task_id]=0.5`; W orthogonal from seed, c zeros; params308.
- Pretraining episode:10 blocks×200 updates=2,000 updates. Actions:
  0=train P_task1 only; 1=train P_task2 only; 2=joint average gradients.
  Probe state6 dims `[log1p(J1),log1p(J2),block_fraction,prev_action_onehot3]`;
  reward log reduction of combined probe `0.5*(J1+J2)` at fixed times[1,3,5].
- Fine-tune after pretraining: reset Adam state to zeros, train held-out
  P_task3 (task-channel code2) for1,000 updates with minibatch RNG seed
  `model_seed+820000`. `SCRATCH` baseline skips pretraining, starts fresh W,c
  and trains P_task3 directly for3,000 updates with same RNG seed/Adam recipe.
- Final evaluation after fine-tune/train: validation/test P_task3 mean of3
  active-output NMSE, pass iff all3 outputsNMSE<=gate0.01. Also evaluate
  retained P_task1/P_task2 validation/test after P_task3 fine-tune
  descriptively. Test never used for scheduling/reward/decisions.

## Frozen arms (6×3 fresh seeds=18 runs)

- `JOINT`: pretrain action2 every block (2,000 updates), then fine-tune1,000.
- `ALTERNATE`: pretrain action0 even blocks/action1 odd blocks, then fine-tune.
- `REINFORCE`, `A2C`, `PPO`: meta-RL policy6→32 tanh→32 tanh→3 logits
  (+critic linear32→1 for A2C/PPO), trained over50 meta-training episodes per
  seed; episode e uses fresh initial seed `model_seed+100000+e*101`,
  minibatch RNG `episode_seed+900000`, policy RNG deterministic from
  `torch.manual_seed(model_seed)`; reward probe only. REINFORCE uses gamma0.95
  moving baseline, entropy0.01; A2C one-step contextual TD critic0.5; PPO
  rollouts5 episodes,4epochs clip0.2 critic0.5 entropy0.01; Adam policy
  lr0.003 clip1. After meta-training evaluate deterministic greedy policy on
  held-out episode seed=`model_seed`, minibatch RNG=`model_seed+900000`, then
  fine-tune P_task3 1,000 updates.
- `SCRATCH`: no pretraining; train P_task3 3,000 updates from fresh seed with
  RNG=`model_seed+820000` (descriptive matched-total-update baseline).
- Baselines JOINT/ALTERNATE likewise evaluate one held-out pretraining episode
  seed=`model_seed`, minibatch RNG=`model_seed+900000`, then fine-tune.

## Frozen criteria and verdicts

- Summary per arm over3 seeds: final P_task3 validation/test pass counts out of
  3, median final P_task3 test/val NMSE, pretraining P1/P2 test means, retained
  P1/P2 means, action sequences, CPU.
- For each RL arm A:
  `beats_joint` true iff final P_task3 test pass count(A) >= pass count(JOINT)
  AND median P_task3 test mean(A) < median(JOINT);
  `beats_alternate` true iff pass count(A) >= pass count(ALTERNATE) AND
  median(A) < median(ALTERNATE); `arm_supported` iff both.
- Verdicts `H08_RL_REINFORCE_TRANSFER_SUPPORTED`/`...NOT_SUPPORTED`,
  `H08_RL_A2C_TRANSFER...`, `H08_RL_PPO_TRANSFER...`; overall
  `H08_RL_BASIS_TRANSFER_SUPPORTED` iff at least one RL arm supported, else
  `H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`. Report JOINT/ALTERNATE/SCRATCH
  comparisons descriptively; no threshold changes after outcomes. Broad
  H08/R07 remains NOT_VERIFIED even if overall narrow success.

## Limits

Synthetic quadratic-basis3-task setting, one width14 K1 A2,10 pretrain
blocks×200 updates+1,000 fine-tune,3-action scheduling MDP,50 meta-episodes
per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP
only; no unknown-primitive discovery, unnamed/independence/equivalence/circuit
claim, language, theorem or final-target verification.

## Artifacts

`src/h08rl_freeze.py`, `src/h08rl_runner.py`, `src/h08rl_archive_manifest.py`,
`src/h08rl_verify.py`, config `configs/h08_rl_basis_transfer_v5.json`,
`experiments/h08_rl_basis_transfer_v5/`,
`reports/H08_RL_BASIS_TRANSFER_V5.md`.
