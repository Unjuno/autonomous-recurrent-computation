# H06/R05/H08/R07/R12 RL-adaptive experience-replay scheduling v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_RL_REPLAY_SCHEDULING_V1.md`; experiment: `../experiments/h06_rl_replay_scheduling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_RL_REPLAY_SCHEDULING_NOT_SUPPORTED`**; all three RL arms `..._NOT_SUPPORTED` under frozen criteria, although replay restored old-task gates and RL arms passed all three tasks on 3/3 seeds. Independent verifier v2 PASS 6/6 full training replay max diff 0; new attempts 18; cumulative ledger 2,516.

Fresh data seed2026129400, model/policy seeds2026129401–9403. Raw split train2048/probe512/val512/test2048; shared basis `b=[.5u²,.5v²,.5uv]` with fresh TaskA/B/C mixers; ARC width14 K1 A2 horizon6 task-channel input, fixed readout, params308=W196+C112, MAC1176; batch32,lr.001,clip1,gate all3 outputs≤.01 per task; three stages ×2,000 updates (A; B with replay; C with replay), 10 blocks×200 per stage. Replay action r∈{0..3}: average current-task gradient with r old-task minibatch gradients round-robin. Fixed arms r0/r1/r3; RL arms choose r per block (9-dim probe state, log-reduction reward, 50 meta-episodes, greedy eval). 18 runs all ok.

## Results (medians over3 seeds)

| Arm | A pass | B pass | C pass | Total (/9) | All-3 (/3) | A mean | B mean | C mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NO_REPLAY | 0/3 | 0/3 | 3/3 | 3 | 0 | 0.95356 | 1.04377 | 0.00067473 | 0.65739 | 13.81 |
| FIXED_ONE | 3/3 | 0/3 | 3/3 | 6 | 0 | 0.00119070 | 2.56448 | 0.00163971 | 0.85580 | 23.59 |
| FIXED_THREE | 3/3 | 3/3 | 2/3 | 8 | 2 | 0.00126575 | 0.00269967 | 0.00305126 | **0.00265193** | 43.81 |
| REINFORCE | 3/3 | 3/3 | 3/3 | **9** | **3** | 0.00180058 | 0.00310396 | 0.00305126 | 0.00265193 | 1790.78 |
| A2C | 3/3 | 3/3 | 3/3 | **9** | **3** | 0.00180058 | 0.00202340 | 0.00305126 | 0.00265193 | 1935.89 |
| PPO | 3/3 | 3/3 | 3/3 | **9** | **3** | 0.00131973 | 0.00253032 | 0.00305126 | 0.00265193 | 1727.19 |

- **Frozen criteria:** retention_improved true all RL arms; acquisition_preserved false (C median .0030513 > NO_REPLAY .0006747 despite C pass3=3); beats_no_replay true; beats_fixed_one true; beats_fixed_three false (combined medians exactly equal .00265193, strict < required; pass9≥8). arm_supported false all → NOT_SUPPORTED all; overall `H06_RL_REPLAY_SCHEDULING_NOT_SUPPORTED`. Fixed references FIXED_ONE/FIXED_THREE `H06_REPLAY_FIXED_NOT_SUPPORTED`.
- **Behavior:** replay is the first mechanism in this proxy series to restore A/B test gates under sequential learning; RL arms achieved all-three pass on every seed (3/3) vs fixed-three 2/3, but tie exactly with fixed-three on the frozen median criterion. C median NMSE slightly worse than C-only training, the cost of protecting old tasks.
- **Schedules:** REINFORCE `[2×11,3×9]`/`[3×20]`/`[2×11,3,0,3,0,3,0,3,0,3]`; A2C `[1×11,2×9]`/`[3×20]`/`[1×10,3×8,2,3,2]`; PPO `[2×11,3×9]`/`[3×20]`/`[1×10,3×10]` → policies converge to high replay (mostly fixed-three regime). RL CPU1727–1936s vs13.8–43.8s fixed, no efficiency claim.
- **Preserved failure:** frozen v1 runner crashed after 3 NO_REPLAY runs on the first RL meta-episode (state_dim10 vs actual 9; prereg "10-dim" label is an arithmetic erratum, frozen unchanged). `attempt1_runner_error.txt` documents it; v2 fixed only state_dim; planned unique runs remain 18.
- **Interpretation:** data replay strongly outperforms prior gradient-mixture rehearsal for retention in this proxy, but RL scheduling does not strictly exceed fixed strong replay under frozen criteria, and the C-acquisition median tradeoff blocks support. Toy proxy only; broad H06/R05/H08/R07/R12/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06rpl_verify_v2.py`: **PASS 6/6** (`experiments/h06_rl_replay_scheduling_v1/verification.json`):8 pre-run text hashes + dataset SHA256 `a301f4a0610bd05b3d407de994bb17733c71c1ae032d27099c14f3b318ede1fa`; archive46 files/697,652 bytes full hashes(data1,records18,model18,policy9);18-run grid all ok; three-stage replay all18 runs matches checkpoints/metrics/diagnostics max diff0; params, summary, criteria, verdicts and ledger(18 new,prior2498,cumulative2516) recomputed.
- Code: `src/h06rpl_freeze.py`, `src/h06rpl_runner.py`, `src/h06rpl_runner_v2.py`, `src/h06rpl_archive_manifest.py`, `src/h06rpl_verify.py`, `src/h06rpl_verify_v2.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h06_rl_replay_scheduling_v1.json`; prereg `preregistration/H06_RL_REPLAY_SCHEDULING_V1.md`; experiment `experiments/h06_rl_replay_scheduling_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_rl_replay_scheduling_v1`.
- Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params, 3 stages×10 blocks×200 updates=6,000, replay counts0–3, 50 meta-episodes per RL seed, 3 fresh seeds, CPU NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing), probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; stored-data replay assumed free (no memory/transport economics); single-neuron ablation proxy only; no full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture, biological or broad H06/R05/H08/R07/R12/final-target claim.
