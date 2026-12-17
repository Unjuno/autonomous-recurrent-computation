# H16/R18 synchronization mechanism v2 (wider phase bank, three-task retention, phase diagnostics) — result report

Date: 2026-12-18 (Asia/Tokyo). Prereg: `../preregistration/H16_SYNC_COUPLED_V2.md`; experiment: `../experiments/h16_sync_coupled_v2/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H16_SYNC_COUPLING_V2_NOT_SUPPORTED`** and **`H16_SYNC_SPECIFIC_EFFECT_V2_NOT_SUPPORTED`**; all four non-baseline arms NOT_SUPPORTED. Independent verifier PASS6/6 full replay max diff0; new attempts15; cumulative ledger2,498.

Fresh data seed2026129300, model seeds2026129301–9303. Raw uniform[-1,1]^2 split train2048/probe512/val512/test2048; shared basis + fresh TaskA/B/C mixers; targets at readout steps2/4/6; ARC-style torch core width14 horizon6; sequential A→B→C 2,000 updates each (6,000 total), Adam lr.001, batch32, clip1, CPU single thread per run6 workers. Arms: BASELINE, SYNC_WHEN_NEEDED_K4 (130 sync params), SYNC_WHEN_NEEDED_K8 (258), AUX_SAME_CAPACITY_H9 (275≥258), SYNC_PHASE_BROKEN_K8 (permuted observation).

## Results (medians over3 seeds)

| Arm (params) | A pass | B pass | C pass | A mean | B mean | C mean | Combined | All-3 pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 0/3 | 3/3 | 1.5022 | 2.2076 | 0.0032798 | **1.1905** | 0/3 |
| SYNC_WHEN_NEEDED_K4 (326) | 0/3 | 0/3 | 3/3 | 3.8709 | 4.8260 | 0.0011866 | 2.5083 | 0/3 |
| SYNC_WHEN_NEEDED_K8 (454) | 0/3 | 0/3 | 3/3 | 4.6580 | 6.5238 | 0.0016423 | 3.7279 | 0/3 |
| AUX_SAME_CAPACITY_H9 (471) | 0/3 | 0/3 | 2/3 | 3.7143 | 4.9810 | 0.0050048 | 2.8993 | 0/3 |
| SYNC_PHASE_BROKEN_K8 (454) | 0/3 | 0/3 | 3/3 | 4.1905 | 5.1140 | 0.0013127 | 3.7182 | 0/3 |

- Criteria vs BASELINE (old tasks A and B both improved with pass≥; C acquisition preserved; composite all-3≥ and combined<; all required): no arm retained A/B; sync arms preserved C but composite false → NOT_SUPPORTED all; aux lost C2/3. Sync-specific (K8 supported, controls not) → NOT_SUPPORTED; overall `H16_SYNC_COUPLING_V2_NOT_SUPPORTED`.
- k8 vs k4 combined medians: 3.7279 vs 2.5083 (wider bank worse; params454 vs326).
- **Phase diagnostics:** order parameter K4 .7751 / K8 .8967 / PHASE_BROKEN .8770; locking error .6091/.6165/.6027. High order but equal ~.6 locking error even when observation is scrambled → no evidence of specific locking to ARC dynamics; coherence is internal.
- **Interpretation:** sync does not preserve earlier tasks in a three-task protocol, does not beat baseline combined performance, and k8 offers no benefit; v1's lone when-needed positive (two tasks) does not extend. TaskC acquisition is preserved/slightly better in sync arms at cost of A/B forgetting. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h16v2_verify.py`: **PASS 6/6** (`experiments/h16_sync_coupled_v2/verification.json`):10 pre-run text hashes + dataset SHA256 `e8fe803e69a506bae73fa39789fc3625cc7c2c3c936cde039170a93c72af11c7`; archive31 files/547,039 bytes full hashes;15-run grid all ok; full three-phase training replay all15 matches state dicts/metrics/diagnostics max diff0; params, summary, criteria, verdicts, k8-vs-k4 medians and ledger(15 new,prior2483,cumulative2498) recomputed.
- Code: `src/h16_sync_model_v2.py`, `src/h16v2_freeze.py`, `src/h16v2_runner.py`, `src/h16v2_archive_manifest.py`, `src/h16v2_verify.py`, reused frozen `src/h16_sync_model.py`/`src/h10_arc_jepa_v2_model.py`; config `configs/h16_sync_coupled_v2.json`; prereg `preregistration/H16_SYNC_COUPLED_V2.md`; experiment `experiments/h16_sync_coupled_v2/`; external archive `~/ARC_Library/ARC_AOS_h16_sync_coupled_v2`.
- Limits: synthetic shared-basis three-task quadratic proxy, torch core width14 horizon6, oscillator k4/k8, aux275, 5 arms×3 seeds, 6,000 updates, 6 parallel CPU workers; single-neuron ablation/boundary/phase proxies only; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
