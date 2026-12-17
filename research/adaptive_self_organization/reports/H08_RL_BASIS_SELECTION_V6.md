# H08/R07 RL-selected primitive pretraining from an unknown candidate pool v6 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H08_RL_BASIS_SELECTION_V6.md`; experiment: `../experiments/h08_rl_basis_selection_v6/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** **`H08_RL_BASIS_SELECTION_V6_NOT_SUPPORTED`** and **`H08_BASIS_TRANSFER_ANY_NOT_SUPPORTED`**; all five non-reference arms NOT_SUPPORTED. Independent verifier PASS6/6 evaluation+diagnostics replay max diff0; new attempts18; cumulative ledger2,432.

Fresh data seed2026128900, model/policy seeds2026128901–8903. Candidate pool: useful quadratic-basis P1/P2 plus cubic-basis distractors D1/D2; held-out quadratic composite H. Raw split train2048/probe512/val512/test2048; ARC width14 K1 A2 horizon6 task-channel input (5 channels) params308=W196+C112 MAC1176 batch32 lr.001 clip1 gate all3 outputs≤.01/task, CPU single thread/run9 workers. Pretraining10 blocks×200=2000 updates choosing one candidate block (fixed schedules or RL actions); Stage2 H acquisition12×250=3000 updates equal-joint P1,P2,H; H gate evaluated every250 (censored3001). RL50 meta-episodes/seed state10/actions4 terminal reward log(Jinitial/Jfinal) on P1,P2,H probe after Stage2.18 runs all ok, no failures.

## Results (medians over3 seeds)

| Arm | H first-gate median (gated/cens) | H test pass | Old P1/P2 pass (/6) | All3 pass (/3) | P1 test mean | P2 test mean | H test mean | Combined test mean | H-P12 overlap | top4 Jaccard | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NO_PRETRAIN_JOINT | 3001 (0/3) | 0/3 | 4/6 | 0/3 | 0.004194 | 0.007007 | 0.007322 | 0.006609 | 0.852 | 0.800 | 10.70 |
| FIXED_ALTERNATE_USEFUL | 3001 (0/3) | 0/3 | 3/6 | 0/3 | 0.005238 | 0.006557 | 0.007383 | 0.006165 | 0.777 | 0.333 | 13.06 |
| FIXED_ROUNDROBIN_ALL | 3001 (0/3) | 1/3 | 3/6 | 1/3 | 0.005882 | 0.005480 | 0.005828 | 0.005730 | 0.843 | 0.333 | 12.59 |
| REINFORCE | **3000** (2/1) | 2/3 | 4/6 | 0/3 | 0.003524 | 0.005692 | 0.003446 | **0.004711** | 0.833 | 0.600 | 604.61 |
| A2C | 3001 (1/2) | 1/3 | 3/6 | 1/3 | 0.003940 | 0.012457 | 0.008894 | 0.008430 | 0.840 | 0.571 | 593.33 |
| PPO | 3001 (1/2) | 1/3 | **6/6** | 1/3 | 0.003524 | 0.004300 | 0.005922 | 0.004711 | 0.833 | 0.600 | 600.58 |

- Criteria vs NO_PRETRAIN_JOINT: acquisition_cost_reduced iff median H gate<3001 and H test pass≥0; old_tasks_retained iff P1/P2 pass6/6; circuit_reuse_evidence iff overlap≥.5 & top4 Jaccard≥.25. Fixed alternate/roundrobin acquisition false (median3001 not<3001), old false3/6, circuit true; REINFORCE acquisition true (median3000<3001,H pass2/3) but old false4/6,circuit true; A2C acquisition false,old false3/6,circuit true; PPO acquisition false,old true6/6,circuit true; none all3. Any/RL overall NOT_SUPPORTED.
- **Behavior:** pretraining broadly improved combined loss over no-pretrain except A2C; best H median .003446 (REINFORCE) but no arm gated H reliably (0–2/3 test pass). RL schedules: REINFORCE all0/all0/all2; A2C all1/mostly0+two1/all0; PPO all1/all0/mostly1+one2; policy did not consistently avoid distractor D1/D2 (REINFORCE seed8903 chose D1 all blocks yet passed H). Circuit overlap was high even in NO_PRETRAIN (.852/.800), showing threshold not discriminative of shared-basis reuse; single-neuron ablation proxy only.
- **Interpretation:** RL/fixed candidate selection does not jointly deliver held-out H gating, retention6/6 and discriminative circuit reuse under frozen criteria. Broad H08/R07/H06/R12/final targets remain NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h08bs_verify.py`: **PASS 6/6** (`experiments/h08_rl_basis_selection_v6/verification.json`):8 pre-run text hashes + dataset SHA256 `3dac5c105c29bf3f5c9dcb345761a87f1847a55bc613d7603e9f8761b9f675c3`; archive46 files/949,968 bytes full hashes(data1,records18,model18,policy9);18-run grid all ok; full evaluation replay all18 (pretrain actions+Stage2+H gates+metrics+neuron diagnostics) from checkpoints max diff0, params/summary/criteria/verdicts/ledger(18 new,prior2414,cumulative2432) recomputed.
- Code: `src/h08bs_freeze.py`, `src/h08bs_runner.py`, `src/h08bs_archive_manifest.py`, `src/h08bs_verify.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h08_rl_basis_selection_v6.json`; prereg `preregistration/H08_RL_BASIS_SELECTION_V6.md`; experiment `experiments/h08_rl_basis_selection_v6/`; external archive `~/ARC_Library/ARC_AOS_h08_rl_basis_selection_v6`.
- Limits: synthetic candidate pool two useful quadratic/two cubic-distractor + heldout quadratic composite, one width14 K1 A2 model308 params, pretrain10×200+Stage2 12×250 updates,50 meta-episodes per RL seed,3 fresh seeds,CPU NumPy ARC vs PyTorch policy (9 workers; per-run CPU timing); verifier replays evaluation+diagnostics only, not meta-training trajectories; no full primitive discovery/equivalence/economic movement cost, language/KV-cache/scaled architecture/biological or broad H08/R07/H06/R12/final-target claim.
