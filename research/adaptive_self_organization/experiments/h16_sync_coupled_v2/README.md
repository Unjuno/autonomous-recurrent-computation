# H16/R18 synchronization mechanism v2: wider phase bank, three-task cumulative retention and phase-locking diagnostics

Status: **COMPLETE — overall `H16_SYNC_COUPLING_V2_NOT_SUPPORTED` and `H16_SYNC_SPECIFIC_EFFECT_V2_NOT_SUPPORTED`; all four non-baseline arms NOT_SUPPORTED. With three sequential tasks A→B→C, TaskA and TaskB were never retained (0/3 test pass in every arm) while TaskC passed3/3 in all arms; adding sync actually worsened A/B median NMSE relative to baseline (K4 A3.8709/B4.8260, K8 A4.6580/B6.5238 vs baseline A1.5022/B2.2076). k8 was worse than k4. Measured phase order parameter is high (.775/.897) but phase-locking error is ~.60 in real and phase-broken arms alike → phases are self-coherent but not demonstrably locked to ARC dynamics. Independent verifier PASS 6/6 full training replay max diff 0.** New learning attempts **15** (5 arms ×3 fresh seeds); cumulative ledger **2,498** under user-authorized no-fixed-cap phase.

Fresh data seed `2026129300`, model seeds `2026129301–9303`. Raw uniform[-1,1]^2 split train2048/probe512/validation512/test2048; shared basis `b=[.5u²,.5v²,.5uv]`; fresh mixers for TaskA/B/C; targets at readout steps2/4/6 of the ARC-style torch core width14/horizon6/fixed readout, task-channel input. Sequential A→B→C, 2,000 updates each (6,000 total), Adam lr0.001 over core+sync/aux, batch32, clip1, CPU single thread per run (6 parallel workers).

Sync module: phase θ∈R^k with own parameters (`obs=tanh(P_obs h)`, `θ←θ+dt(ω+κ⊙sin(obs−θ))`, `h←h+gate·(α⊙cosθ)P_injᵀ`). k4=130 params, k8=258 params; aux MLP 14→9→14 =275 params (≥258, disclosed); phase-broken uses a fixed coordinate permutation.

## Results (medians over 3 seeds; pass counts over 3 seeds)

| Arm (params) | A test pass | B test pass | C test pass | A test mean | B test mean | C test mean | Combined test mean | All-3 pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASELINE (196) | 0/3 | 0/3 | 3/3 | 1.5022 | 2.2076 | 0.0032798 | **1.1905** | 0/3 |
| SYNC_WHEN_NEEDED_K4 (326) | 0/3 | 0/3 | 3/3 | 3.8709 | 4.8260 | 0.0011866 | 2.5083 | 0/3 |
| SYNC_WHEN_NEEDED_K8 (454) | 0/3 | 0/3 | 3/3 | 4.6580 | 6.5238 | 0.0016423 | 3.7279 | 0/3 |
| AUX_SAME_CAPACITY_H9 (471) | 0/3 | 0/3 | 2/3 | 3.7143 | 4.9810 | 0.0050048 | 2.8993 | 0/3 |
| SYNC_PHASE_BROKEN_K8 (454) | 0/3 | 0/3 | 3/3 | 4.1905 | 5.1140 | 0.0013127 | 3.7182 | 0/3 |

- **Frozen criteria vs BASELINE** (old tasks: A and B medians < baseline AND A/B pass≥; acquisition: C median ≤ AND C pass≥; composite: all-3 pass≥ AND combined <; all required): no arm met old-task retention; K4/K8/broken preserved C acquisition but composite false → all `H16V2_*_NOT_SUPPORTED`; aux also lost C (2/3). `sync_specific` requires K8 supported and controls not → `H16_SYNC_SPECIFIC_EFFECT_V2_NOT_SUPPORTED`; overall `H16_SYNC_COUPLING_V2_NOT_SUPPORTED`.
- **k8 vs k4:** combined medians K8 3.7279 > K4 2.5083 → wider phase bank did not help; params 454 vs326.
- **Phase diagnostics (taskC validation, medians):** K4 order .7751/lock error .6091; K8 order .8967/.6165; PHASE_BROKEN order .8770/.6027. The order parameter is high in all sync arms including the deliberately broken one, and locking error is essentially equal (~.60–.62) → no evidence that the mechanism specifically locks to ARC temporal/spectral structure; the observed coherence is internal to the oscillator.
- **Interpretation:** in the three-task protocol, sync does not preserve earlier tasks, does not beat baseline combined performance, and k8 offers no benefit over k4; its measured phase behavior does not discriminate coherent from scrambled observation. This is a negative replication/extension of v1's always-on result (v1's single supported when-needed arm was two-task only). Task C acquisition is preserved or slightly improved in all sync arms but at the cost of forgetting A/B. Toy proxy only; broad H16/R18 NOT_VERIFIED.
- **Next hypotheses:** add explicit phase-locking loss to ARC next-step state; event-triggered engagement on probe-loss rise; two-timescale (slow/fast) oscillator bank; per-phase injection magnitudes; test on tasks with genuinely periodic temporal structure where spectral locking is meaningful; test replay buffer of task A/B inputs inside Phase3 to separate forgetting from sync usage.

## Verification and limits

Independent verifier `h16v2_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `e8fe803e69a506bae73fa39789fc3625cc7c2c3c936cde039170a93c72af11c7`; archive31 files / 547,039 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; verifier replays all three training phases (6,000 updates) for all15 runs in parallel workers, matches final state dicts max diff0, all-task val/test NMSE/pass/means max diff0, neuron-ablation/boundary/phase diagnostics max diff0, params (196/326/454/471; sync130/258, aux275), summary, criteria, verdicts, k8-vs-k4 medians and ledger(15 new, prior2483, cumulative2498) recomputed. Limits: synthetic shared-basis three-task quadratic proxy, ARC-style torch core width14 horizon6, one oscillator k4 or k8, aux275 params, 5 arms×3 fresh seeds, 6,000 sequential updates, 6 parallel CPU workers; single-neuron ablation, boundary knockout and phase order/coupling proxies only; no spectral proof, full circuit equivalence, biological validation or economic movement cost; broad H16/R18/final-target claim NOT_VERIFIED.
