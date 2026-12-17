# H08/R07 RL-scheduled multi-task basis pretraining and held-out transfer v5

Status: **COMPLETE — `H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`; REINFORCE/A2C/PPO fail to beat JOINT and/or ALTERNATE on held-out P_task3; SCRATCH3/3 strongly outperforms all pretrained arms; independent verifier PASS 6/6.** New learning attempts **18** (6 arms×3 fresh seeds); cumulative ledger **2,078** under user-authorized no-fixed-cap phase.

Fresh data seed2026127400, model/policy seeds2026127401–7403. Quadratic basis `[0.5u²,0.5v²,0.5uv]` with M1=P_task1, M2=P_task2 pretraining tasks, M3=held-out P_task3. Shared ARC model width14 K1 A2 horizon6 active[1,3,5], task-channel input, params308, batch32 lr0.001 CPU single thread. Pretraining 10 blocks×200 updates=2,000 updates choosing actions0=P1,1=P2,2=joint; then fresh Adam and fine-tune P_task3 for1,000 updates. Probe state6 dims `[log1p(J1),log1p(J2),block_fraction,prev_action_onehot3]`; reward log reduction of `0.5*(J1+J2)`. RL trains50 meta-episodes per seed then greedy eval on held-out seed; JOINT/ALTERNATE baselines one held-out episode; SCRATCH directly trains P_task3 3,000 updates from fresh W,c.

## Results (medians over3 seeds)

| Arm | P3 Val pass | P3 Test pass | Median P3 test mean NMSE | Median P3 val mean NMSE | Retained P1 test mean | Retained P2 test mean | MLP actions prefix (seed7301/7302/7303) | CPU s |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| JOINT | 1/3 | 1/3 | 0.00873418 | 0.00815815 | 1.6349 | 1.4765 | all2 | 2.83 |
| ALTERNATE | 1/3 | 1/3 | 0.01842198 | 0.01738758 | 0.6834 | 1.1455 | 0/1 alternating | 1.75 |
| REINFORCE | 1/3 | 1/3 | 0.02016816 | 0.01872543 | 1.8581 | 0.9353 | varied schedules | 77.66 |
| A2C | 1/3 | 1/3 | 0.00873418 | 0.00815815 | 1.6349 | 1.4765 | all2 | 107.20 |
| PPO | 1/3 | 1/3 | 0.02421454 | 0.02204758 | 0.8721 | 0.8139 | `[1,2,2,...]` all seeds | 87.11 |
| SCRATCH | **3/3** | **3/3** | **0.00168502** | **0.00203832** | 3.0304 | 4.2721 | none | 1.75 |

- Frozen criteria compare each RL arm's P_task3 test pass count and median test NMSE to JOINT and ALTERNATE. JOINT/ALTERNATE both1/3 pass with medians .008734/.018422. REINFORCE1/3 at .020168 fails both; A2C exactly equals JOINT (not strict improvement; beats ALTERNATE only) → NOT_SUPPORTED; PPO1/3 at .024215 fails both → NOT_SUPPORTED. Overall **`H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`**.
- RL schedules: A2C collapses to all-joint [2×10] identical to JOINT; PPO all seeds choose taskB once then joint [1,2×9]; REINFORCE seed7301 `[0,0,0,0,1,2,0,2,0,2]`, seed7302 `[0,1,1,1,1,1,1,1,1,1]`, seed7303 `[1,2,2,...]`. None yields better held-out P_task3 than joint baseline; A2C exactly reproduces JOINT because same action sequence and evaluation seed.
- **SCRATCH dominance:** direct P_task3 training3,000 updates passes3/3 with median .001685, ~5.18× lower NMSE than JOINT and ~12× lower than RL arms. Longer shared-basis pretraining/fine-tune pipeline did not transfer advantage over direct target training in this 2,000+1,000 budget.
- **Severe forgetting/retention:** after fine-tuning P_task3 1,000 updates, retained P_task1/2 test means explode to ~0.68–4.27 (gate0.01), showing the shared model overwrote pretraining outputs; no retention benefit.
- CPU: JOINT2.83s/ALTERNATE1.75s/SCRATCH1.75s vs RL77.7–107.2s (50 meta-episodes+eval). No efficiency claim.

## Verification and limits

Independent verifier `h08rl_verify.py`: **PASS 6/6**. Pre-run manifest8 text files + dataset SHA256 `5edda0e6741d48fbe810560140ab4dad24bf1c62d19a3052c5356b698d8aface`; archive46 files /622,875 bytes full-hash checked (data1, records18, model checkpoints18, policy checkpoints9);18-run grid all `ok`; verifier independently replays every held-out pretraining episode from initial W/c, checks JOINT/ALTERNATE/RL argmax actions, executes all2,000 pretrain updates +1,000 P_task3 fine-tune or3,000 scratch updates with recorded schedules/masked RNG, matches final checkpoints max diff0 and recomputes P_task3/retention metrics max diff0; policy hashes, criteria/verdicts/ledger(18 new, prior2060, cumulative2078) recomputed. Limits: synthetic quadratic-basis3-task, one width14 K1 A2,10 pretrain blocks×200 updates+1,000 fine-tune,3-action scheduling MDP,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no unknown-primitive discovery, unnamed/independence/equivalence/circuit/language/theorem/final-target claim. Broad H08/R07 remains NOT_VERIFIED.
