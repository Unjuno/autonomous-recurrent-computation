# H08/R07 RL-selected primitive pretraining from an unknown candidate pool, held-out composite acquisition, retention and neuron-profile reuse v6

Status: **COMPLETE — overall `H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED` and `H08_BASIS_TRANSFER_ANY_NOT_SUPPORTED`. All arms mostly failed held-out H test gate; no arm simultaneously met acquisition-cost reduction, P1/P2 retention6/6 and circuit-profile criteria. REINFORCE satisfied acquisition criterion (median H first-gate3000<reference3001, H pass2/3) but retained old tasks only4/6; PPO retained P1/P2 6/6 but did not reduce acquisition median (3001) and H pass1/3; fixed useful/roundrobin schedules reduced median combined loss but did not gate H. Independent verifier PASS 6/6 eval+diagnostics replay max diff0.** New learning attempts **18** (6 arms ×3 fresh seeds); cumulative ledger **2,432** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128900`, model/policy seeds `2026128901–8903`. Candidate pool: useful quadratic-basis tasks P1/P2 and cubic-basis distractor tasks D1/D2; held-out quadratic composite H. Raw split train2048/probe512/validation512/test2048; shared ARC width14 K1 A2 horizon6 task-channel input (five task channels), fixed readout, params308=W196+C112, analytic MAC1176, batch32 lr0.001 clip1 gate all3 outputs≤0.01 per task, CPU single thread/run9 workers. Pretraining: 10 blocks×200=2,000 updates, one candidate task per block (fixed schedules or RL); Stage2 held-out H acquisition: 12 blocks×250=3,000 updates equal-joint over P1,P2,H; gate H evaluated every250 updates (censored3001). RL meta-training 50 episodes/seed, state10, 4 actions, terminal reward `log(J_initial/J_final)` on P1/P2/H probe after fixed Stage2. 18 runs all `ok`, no failures.

## Results (medians over3 seeds)

| Arm | H first-gate median (gated/cens) | H test pass | Old P1/P2 pass (/6) | All3 pass (/3) | P1 test mean | P2 test mean | H test mean | Combined test mean | H-P12 overlap | top4 Jaccard | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NO_PRETRAIN_JOINT | 3001 (0/3) | 0/3 | 4/6 | 0/3 | 0.004194 | 0.007007 | 0.007322 | 0.006609 | 0.852 | 0.800 | 10.70 |
| FIXED_ALTERNATE_USEFUL | 3001 (0/3) | 0/3 | 3/6 | 0/3 | 0.005238 | 0.006557 | 0.007383 | 0.006165 | 0.777 | 0.333 | 13.06 |
| FIXED_ROUNDROBIN_ALL | 3001 (0/3) | 1/3 | 3/6 | 1/3 | 0.005882 | 0.005480 | 0.005828 | 0.005730 | 0.843 | 0.333 | 12.59 |
| REINFORCE | **3000** (2/1) | 2/3 | 4/6 | 0/3 | 0.003524 | 0.005692 | 0.003446 | **0.004711** | 0.833 | 0.600 | 604.61 |
| A2C | 3001 (1/2) | 1/3 | 3/6 | 1/3 | 0.003940 | 0.012457 | 0.008894 | 0.008430 | 0.840 | 0.571 | 593.33 |
| PPO | 3001 (1/2) | 1/3 | **6/6** | 1/3 | 0.003524 | 0.004300 | 0.005922 | 0.004711 | 0.833 | 0.600 | 600.58 |

- **Frozen criteria vs NO_PRETRAIN_JOINT:** acquisition_cost_reduced iff median H gate <reference3001 and H test pass≥reference0; old_tasks_retained iff P1/P2 pass6/6; circuit_reuse_evidence iff median overlap≥0.5 and top4 Jaccard≥0.25.
  - FIXED_ALTERNATE_USEFUL: acquisition false (median3001 not<3001), old false3/6, circuit true → NOT_SUPPORTED.
  - FIXED_ROUNDROBIN_ALL: acquisition false (median3001), old false3/6, circuit true → NOT_SUPPORTED.
  - REINFORCE: acquisition **true** (median3000<3001, H pass2≥0), old **false**4/6, circuit true → NOT_SUPPORTED.
  - A2C: acquisition false (3001), old false3/6, circuit true → NOT_SUPPORTED.
  - PPO: acquisition false (3001), old **true**6/6, circuit true → NOT_SUPPORTED.
  - Any-supported and RL overall both NOT_SUPPORTED.
- **Behavior:** pretraining broadly improved combined loss over no-pretrain except A2C; REINFORCE achieved best median H test mean .003446 and gate2/3, but no arm acquired H reliably across3 seeds (only 0–2/3 H test pass). RL pretrain schedules: REINFORCE seeds all0, all0, all2; A2C all1, mostly0 with two late1, all0; PPO all1, all0, mostly1 with one2. Master policy did not avoid cubic distractor consistently (REINFORCE seed8903 chose D1 all blocks yet passed H test); terminal reward over50 episodes/500 decisions insufficient to produce robust basis selection. Circuit profile overlap was high even in NO_PRETRAIN (.852, top4 .800), so threshold did not discriminate shared-basis reuse; single-neuron ablation proxy only.
- **Interpretation:** RL or fixed selection from unknown candidate pool does not yield simultaneous acquisition-cost reduction, retention and discriminative circuit reuse under frozen gate; failures center on inconsistent held-out H gate and inability of RL to jointly optimize retention and acquisition. Synthetic toy only; broad H08/R07/H06/R12/final targets remain NOT_VERIFIED.

## Verification and limits

Independent verifier `h08bs_verify.py`: **PASS 6/6**. Pre-run manifest8 text hashes+dataset SHA256 `3dac5c105c29bf3f5c9dcb345761a87f1847a55bc613d7603e9f8761b9f675c3`; archive46 files / 949,968 bytes full hashes(data1,records18,model18,policy9);18-run grid all `ok`; verifier replays all18 evaluation episodes from checkpoints (pretrain actions + Stage2 equal-joint + H validation gates + final metrics + neuron-ablation diagnostics), matches checkpoints/traces/metrics/diagnostics max diff0; params, summary, criteria, verdicts and ledger(18 new,prior2414,cumulative2432) recomputed. Limits: synthetic two-useful/two-cubic-distractor candidate pool + held-out quadratic composite, one width14 K1 A2 model308 params, pretrain10×200+Stage2 12×250 updates,50 meta-episodes per RL seed,3 fresh seeds,CPU NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing); verifier replays evaluation episodes+diagnostics only, not meta-training trajectories; no full primitive discovery/equivalence/economic movement cost, language/KV-cache/scaled architecture/biological or broad H08/R07/H06/R12/final-target claim.
