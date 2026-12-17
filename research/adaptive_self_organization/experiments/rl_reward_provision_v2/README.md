# 3-teacher RL reward-provision meta-optimization v2 (120 assignments)

Status: **COMPLETE — `RL_REWARD_PROVISION_V2_NOT_SUPPORTED`; none of REINFORCE/A2C/PPO beat FIXED_TIMES under frozen criteria; REINFORCE/A2C beat greedy-probe; independent verifier PASS 6/6.** New learning attempts **15** (5 arms×3 fresh seeds); cumulative ledger **2,045** under user-authorized no-fixed-cap phase.

Fresh data seed2026127200, model/policy seeds2026127201–7203. Three teachers `[0.5u²,0.5uv,0.5u³]`, width14 K1 A2 horizon6,10 blocks×200 updates=2,000 updates/model, batch32 lr0.001 CPU single thread. Action space all **120** ordered injective triples `(t0,t1,t2)` over horizon6. Probe state `log1p(E_probe)` 3×6 + block fraction (19 dims); reward log reduction of probe objective `mean_k min_j E[k,j]`. RL policies train50 meta-episodes per seed then evaluated greedily on held-out seed; final assignment validation-calibrated among120 then applied to test.

## Results (medians over3 seeds)

| Arm | Val pass | Test pass | Median final test mean NMSE | Median final val mean NMSE | Selected times by seed | Median CPU s |
|---|---:|---:|---:|---:|---|---:|
| FIXED_TIMES [1,3,5] | 3/3 | 3/3 | 0.00113544 | 0.00115782 | [1,3,5] all | 1.20 |
| GREEDY_PROBE | 1/3 | 1/3 | 0.02844459 | 0.02740505 | [5,0,3]/[1,2,4]/[5,3,1] | 1.20 |
| REINFORCE | 3/3 | 3/3 | 0.00123106 | 0.00134627 | [4,2,3]/[3,5,4]/[4,5,1] | 59.25 |
| A2C | 2/3 | 2/3 | **0.00078968** | **0.00084262** | [3,5,1]/[2,3,4]/[5,2,3] | 59.55 |
| PPO | 1/3 | 1/3 | 0.04831374 | 0.04653174 | [4,2,3]/[3,2,0]/[2,5,1] | 59.64 |

- Frozen criteria per RL arm: `beats_fixed` iff median test NMSE lower than FIXED and test pass count≥FIXED; `beats_greedy` analogously. FIXED is3/3 at .001135; GREEDY1/3 at .028445.
- REINFORCE:3/3 at .001231, median slightly worse than FIXED → beats_fixed false; beats_greedy true → NOT_SUPPORTED.
- A2C: median .000790 lower than FIXED but only2/3 pass <3 → beats_fixed false; beats_greedy true → NOT_SUPPORTED. This is a quality-vs-reliability tradeoff: better average on solved seeds, one seed failed gate .0465.
- PPO:1/3 at .048314, worse than both FIXED median and pass count (beats_fixed false) and worse than greedy (beats_greedy false) → NOT_SUPPORTED.
- Overall **`RL_REWARD_PROVISION_V2_NOT_SUPPORTED`**; verdicts `RL_REINFORCE_REWARD_OPT_NOT_SUPPORTED`, `RL_A2C_REWARD_OPT_NOT_SUPPORTED`, `RL_PPO_REWARD_OPT_NOT_SUPPORTED`.
- Scaling from v1 (2 teachers/30 actions) to v2 (3 teachers/120 actions): RL no longer cleared all frozen criteria. FIXED_TIMES [1,3,5] is much stronger relative to probe-greedy oscillations; only A2C median improved over fixed but lost one seed. RL meta-training CPU~59–60s/run vs baselines~1.2s (extra50 episodes), no efficiency claim.
- Params model308 all arms; policy MLP19→32→32→120 larger than v1. Complete per-seed/action/return records in archive.

## Verification and limits

Independent verifier `rlrp2_verify.py`: **PASS 6/6**. Pre-run manifest8 text files + dataset SHA256 `15e2d92e1f9967a894378cc0b1261194268c4de9ea780bdf3de9b3e9ff81c1c9`; archive40 files /513,018 bytes full-hash checked (data1, records15, model checkpoints15, policy checkpoints9);15-run grid all `ok`; verifier independently replays every held-out evaluation episode from initial W, checks fixed/greedy/RL policy argmax actions each block, performs all2,000 updates with recorded actions/masked RNG, matches final checkpoints max diff0, recomputes validation-calibrated test metrics max diff0, verifies policy checkpoints and criteria/verdicts/ledger(15 new, prior2030, cumulative2045). Limits: synthetic three-teacher polynomial task, one width14 K1 A2,10 blocks×200 updates,120 assignments,50 meta-training episodes per RL seed,3 fresh seeds, CPU/NumPy ARC vs PyTorch policy, probe-state MDP only; no universal optimizer, large-scale ARC, language, circuit-sharing, theorem or final-target claim.
