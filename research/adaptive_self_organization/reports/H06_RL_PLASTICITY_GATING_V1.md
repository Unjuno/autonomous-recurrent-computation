# H03/R09/H06/R05/R12 RL-adaptive plasticity gating v1 — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H06_RL_PLASTICITY_GATING_V1.md`; experiment: `../experiments/h06_rl_plasticity_gating_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H06_RL_PLASTICITY_GATING_NOT_SUPPORTED`**; REINFORCE/A2C/PPO all NOT_SUPPORTED. Independent verifier v4 PASS6/6 full evaluation replay max diff0; new attempts21; cumulative ledger2,651.

Fresh data seed2026130200, model/policy seeds2026130201–0203. Three-task sequential A→B→C (Phase1 A2,500; Stage2 B10×200; Stage3 C10×200), shared ARC width14 K1 A2 params308=W196+C112; per block action: update W+c / W only / c only / freeze. Fixed arms constant; RL arms select per block (state9, reward stage J log-reduction,50 meta-episodes, greedy eval).21 runs all ok.

## Results (medians over3 seeds; task passes over3 seeds×3 tasks, max9)

| Arm | Passes (/9) | All-3 (/3) | A mean | B mean | C mean | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|
| FIXED_ALL (reference) | 3 | 0 | 2.273 | 1.399 | 0.0005649 | 1.386 | 16.2 |
| FIXED_W_ONLY | 3 | 0 | 3.131 | 1.303 | 0.001237 | 1.478 | 16.9 |
| FIXED_C_ONLY | 0 | 0 | 2.921 | 2.577 | 0.11 | 1.869 | 17.4 |
| FIXED_FREEZE | 2 | 0 | **0.004774** | 9.277 | 5.96 | 5.081 | 17.9 |
| REINFORCE | 2 | 0 | 2.263 | 0.6572 | 0.000933 | 1.311 | 887.8 |
| A2C | 3 | 0 | **1.363** | 2.202 | 0.000876 | **1.189** | 886.5 |
| PPO | 3 | 0 | 1.291 | 4.720 | 0.001145 | 2.377 | 854.2 |

- Criteria vs FIXED_ALL: no RL arm retained both A and B (A2C A better/B worse; PPO A better/B much worse; REINFORCE B best/A barely better with 2<3 passes) → all NOT_SUPPORTED; overall NOT_SUPPORTED. Fixed arms all NOT_SUPPORTED (ALL reference).
- **Mechanistic read:** c-only cannot acquire new tasks (C .11, 0/3) → c is not a sufficient plasticity substrate; freeze protects A best (2/3 pass, median .0048) but blocks B/C; W plasticity is necessary for acquisition; no gating policy kept A while acquiring B/C. Consistent with the shared-solution/subspace-competition picture in `notes/FIRST_PRINCIPLES_2026_12_18.md`.
- RL policies mostly collapsed to constants; RL CPU ~854–888s vs16–18s fixed.
- **Failures preserved:** verifier FIXED_ACTION names (v2), runner criteria KeyError after records (runner_v2), verifier run-count literal (v4).
- Toy proxy only; broad H03/R09/H06/R05/R12/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h06pg_verify_v4.py`: **PASS 6/6** (`experiments/h06_rl_plasticity_gating_v1/verification.json`):8 pre-run text hashes+dataset SHA256 `b7384b181eb272dee538bdcf79d16f6002f2842a497224ad47128c90d054d09c`; archive52 files/715,682 bytes full hashes(data1,records21,model21,policy9);21-run grid all ok; full replay all21 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts and ledger(21 new,prior2630,cumulative2651) recomputed.
- Code: `src/h06pg_freeze.py`, `src/h06pg_runner.py`, `src/h06pg_runner_v2.py`, `src/h06pg_archive_manifest.py`, `src/h06pg_verify.py`, `src/h06pg_verify_v2.py`, `src/h06pg_verify_v3.py`, `src/h06pg_verify_v4.py`, reused frozen `src/model_kernel_v1.py`; config `configs/h06_rl_plasticity_gating_v1.json`; prereg `preregistration/H06_RL_PLASTICITY_GATING_V1.md`; experiment `experiments/h06_rl_plasticity_gating_v1/`; external archive `~/ARC_Library/ARC_AOS_h06_rl_plasticity_gating_v1`.
- Limits: synthetic shared-basis three-task quadratic proxy, one width14 K1 A2 model308 params, Phase1 2,500+20 blocks×200=6,500 updates, four gating actions, 50 meta-episodes per RL seed, 3 fresh seeds, CPU NumPy ARC vs PyTorch policy (9 parallel workers; per-run CPU timing), probe-state MDP; verifier replays evaluation episodes and diagnostics only, not meta-training trajectories; single-neuron ablation proxy only; no biological plasticity validation, full circuit equivalence/cumulative-capability proof, unknown primitives, language/KV-cache/scaled architecture or broad H03/R09/H06/R05/R12/final-target claim.
