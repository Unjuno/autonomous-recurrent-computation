# H16/R18 synchronization mechanism v23: readout injection on the three-task retention protocol

Status: **COMPLETE — overall `H16_READOUT_INJECTION_V1_NOT_SUPPORTED` (`H16_READOUT_NOT_SPECIFIC`). On the three-task A→B→C protocol the readout-pair arm was NOT supported (`READOUT_R4` A 2.8836/B 3.9604/C 0.0017611/combined 2.4160 vs BASELINE 2.7118/3.2194/0.0039031/2.0542: A and B medians worse), and neither were its readout-side phase-broken (2.3526) or fixed-`P_inj` (1.9812) controls; the only supported module was full-state injection `STATE_R4` (A 1.9856, B 2.0932, C 0.0024593, combined 1.3605), the opposite location from the two-task v21 result. All arms still pass only TaskC (A/B 0/3 everywhere), so support is relative-median only. Independent verifier v2 PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,887** under user-authorized no-fixed-cap phase.

Fresh data seed `2026131800`, model seeds `2026131801–1803`. Three quadratic-basis tasks with fresh mixers, A→B→C at 2,000 updates each (6,000 total), modules active from Phase2 on and at evaluation, torch core width14/horizon6, rank4 sync (130 params), readout injection masks to h[12],h[13]. `ARM_SPEC` mapping with construction asserts. 15 runs all `ok`.

## Results (medians over 3 seeds)

| Arm (sync params) | A pass | B pass | C pass | A mean | B mean | C mean | All-3 pass | Combined | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (0) | 0/3 | 0/3 | 3/3 | 2.7118 | 3.2194 | 0.0039031 | 0 | 2.0542 | 65.4 |
| READOUT_R4 (130) | 0/3 | 0/3 | 3/3 | 2.8836 | 3.9604 | 0.0017611 | 0 | 2.4160 | 94.4 |
| READOUT_R4_BROKEN (130) | 0/3 | 0/3 | 3/3 | 2.7631 | 4.1747 | 0.0016724 | 0 | 2.3526 | 97.2 |
| READOUT_R4_FIXED (130) | 0/3 | 0/3 | 3/3 | 2.9257 | 2.8183 | 0.0022915 | 0 | 1.9812 | 91.4 |
| STATE_R4 (130) | 0/3 | 0/3 | 3/3 | **1.9856** | **2.0932** | 0.0024593 | 0 | **1.3605** | 82.4 |

- **Frozen criteria vs BASELINE** (old tasks: A and B medians< with pass≥; acquisition: C median≤ with pass≥; composite: all-3 pass≥ and combined<): only `STATE_R4` meets all three → `H16V23_STATE_R4_SUPPORTED`; `READOUT_R4`, `READOUT_R4_BROKEN`, `READOUT_R4_FIXED` are `_NOT_SUPPORTED`.
- **Specificity:** `READOUT_R4` is not supported, so `readout_specific` is false → `H16_READOUT_NOT_SPECIFIC`; overall `H16_READOUT_INJECTION_V1_NOT_SUPPORTED`.
- **Interpretation:** on the three-task protocol the readout-pair injection does not help; full-state injection does (relative medians), reversing the two-task v21 ranking. Combined with v22 (readout gain not specific) this indicates the small injection effects are protocol- and seed-dependent generic perturbations rather than a stable synchronization mechanism. TaskA/TaskB absolute gates are never met in any arm. Toy proxy only; broad H16/R18/final targets NOT_VERIFIED.
- **Next hypotheses:** state injection on three tasks with phase-broken/fixed controls; injection into the readout scalar; longer per-task budgets; replay plus injection.

## Verification and limits

Independent verifier `h16v23_verify_v2.py`: **PASS 6/6**. Pre-run manifest11 text hashes+dataset SHA256 `d5bc179efb033a96a2b30521d47b24a9193bbc16c882732dde97097b5a17616f`; archive31 files / 544,824 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; full replay all15 with the same readout/state/phase/freeze wiring matches state dicts, metrics and diagnostics max diff0; asserts, summary, criteria, readout specificity, verdicts and ledger(15 new, prior2872, cumulative2887) recomputed. Preserved failures: `attempt1_runner_error.txt` (`forward_diag` absent on the v21 model; v2 computed phase diagnostics inline, including a local phi import), `attempt2_runner_error.txt` (final print referenced the old k8_vs_k4 key after analysis.json was written; no artifact missing). Limits: synthetic shared-basis three-task quadratic proxy, torch core width14 horizon6, readout-pair injection masks to h[12],h[13], rank4 (130 active) with phase-broken and fixed-`P_inj` readout controls plus full-state injection, 5 arms×3 fresh seeds, 6,000 sequential updates (2,000 per task), 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; verifier replays full training trajectories; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
