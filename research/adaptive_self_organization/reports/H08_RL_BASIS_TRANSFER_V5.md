# H08/R07 RL-scheduled multi-task basis pretraining and held-out transfer v5 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H08_RL_BASIS_TRANSFER_V5.md`; experiment: `../experiments/h08_rl_basis_transfer_v5/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`; all three RL arms fail frozen comparison vs JOINT, A2C merely equals JOINT; SCRATCH3/3 strongly beats all pretrained arms; independent verifier PASS 6/6; new attempts18; cumulative ledger2,078.

Fresh data seed2026127400, model/policy seeds2026127401–7403. Quadratic basis with M1=P_task1/M2=P_task2 pretraining, M3 held-out P_task3. Shared ARC model width14 K1 A2 horizon6 active[1,3,5], task-channel input, params308, batch32 lr0.001 CPU single thread. Pretrain10 blocks×200 updates=2,000 updates actions0=P1,1=P2,2=joint; then reset Adam/fine-tune P_task3 1,000 updates. Probe state6 dims losses+block+prev-action onehot; reward joint-probe log reduction. RL trains50 meta-episodes per seed then greedy eval on held-out seed; JOINT/ALTERNATE one held-out episode; SCRATCH direct P_task3 3,000 updates fresh model.

## Results (medians over3 seeds)

| Arm | P3 Val pass | P3 Test pass | Median P3 test mean NMSE | Median P3 val mean NMSE | Retained P1 test | Retained P2 test | Pretrain actions seed7301/7302/7303 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| JOINT | 1/3 | 1/3 | 0.00873418 | 0.00815815 | 1.6349 | 1.4765 | all2 | 2.83 |
| ALTERNATE | 1/3 | 1/3 | 0.01842198 | 0.01738758 | 0.6834 | 1.1455 | 0/1 alternating | 1.75 |
| REINFORCE | 1/3 | 1/3 | 0.02016816 | 0.01872543 | 1.8581 | 0.9353 | [0,0,0,0,1,2,0,2,0,2]/[0,1×9]/[1,2×9] | 77.66 |
| A2C | 1/3 | 1/3 | 0.00873418 | 0.00815815 | 1.6349 | 1.4765 | all2 | 107.20 |
| PPO | 1/3 | 1/3 | 0.02421454 | 0.02204758 | 0.8721 | 0.8139 | [1,2×9] all seeds | 87.11 |
| SCRATCH | 3/3 | 3/3 | 0.00168502 | 0.00203832 | 3.0304 | 4.2721 | none | 1.75 |

- Frozen criteria: each RL arm must have P_task3 test pass count≥JOINT/ALTERNATE(1) and median NMSE lower than both. REINFORCE .020168 fails both; A2C exactly equals JOINT .008734 (beats ALTERNATE only, no strict JOINT improvement) → NOT_SUPPORTED; PPO .024215 fails both. Overall `H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`.
- A2C collapses to all-joint identical to JOINT; PPO chooses taskB once then joint all seeds; REINFORCE varied schedules none beat JOINT held-out quality. RL meta-training cannot fix pretraining transfer here.
- SCRATCH direct P_task3 3,000 updates gets3/3 pass median .001685, ~5.18× better than JOINT and ~12× better than RL arms. Shared-basis pretraining+fine-tune has no quality advantage over direct training in this budget.
- Severe forgetting: after1,000 P_task3 fine-tune updates, retained P_task1/2 means ~0.68–4.27 (far above .01), model overwrites pretraining outputs; no retention benefit.
- CPU JOINT2.83s/ALTERNATE1.75s/SCRATCH1.75s vs RL77.66–107.20s; no efficiency claim.

## Verification and artifacts

- Independent verifier `src/h08rl_verify.py`: **PASS 6/6** (`experiments/h08_rl_basis_transfer_v5/verification.json`):8 pre-run text hashes+dataset SHA256 `5edda0e6741d48fbe810560140ab4dad24bf1c62d19a3052c5356b698d8aface`; archive46 files/622,875 bytes full hashes(data1,records18,model checkpoints18,policy checkpoints9);18-run grid all `ok`; independent replay of every held-out pretrain episode checks JOINT/ALTERNATE/RL argmax actions, executes2,000 pretrain+1,000 fine-tune or3,000 scratch updates with recorded schedules/masked RNG, matches final checkpoints max diff0 and recomputes P3/retention metrics max diff0; policy hashes, criteria/verdicts/ledger(18 new,prior2060,cumulative2078) recomputed.
- Code: `src/h08rl_freeze.py`, `src/h08rl_runner.py`, `src/h08rl_archive_manifest.py`, `src/h08rl_verify.py`, reused frozen`model_kernel_v1.py`; config `configs/h08_rl_basis_transfer_v5.json`; prereg `preregistration/H08_RL_BASIS_TRANSFER_V5.md`; experiment `experiments/h08_rl_basis_transfer_v5/`; external archive `~/ARC_Library/ARC_AOS_h08_rl_basis_transfer_v5`.
- Limits: synthetic quadratic-basis3-task, one width14 K1 A2,10 pretrain blocks×200 updates+1,000 fine-tune,3-action scheduling MDP,50 meta-episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no unknown-primitive discovery/unnamed/independence/equivalence/circuit/language/theorem/final-target claim. Broad H08/R07 remains NOT_VERIFIED.
