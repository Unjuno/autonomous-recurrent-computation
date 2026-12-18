# H06/R05/R12 width capacity-vs-representation test v7

Status: **COMPLETE — `H06_WIDTH_EFFECT_V1_NOT_SUPPORTED` (capacity-consistent): `w56_better` true, `capacity_effect` true (W56 combined < W56_SUBSET28), `representation_effect` false (W56_SUBSET28 not < W28). So the width-56 advantage is explained by the number of active parameters, not by the wider 56-dim representation itself: restricting a width-56 state to a 28-dim learnable block (active parameters exactly equal to W28, total capacity equal to W56) does not beat W28.** No arm met the per-arm criteria vs the W28 reference (fixed replay is the only retention-rich arm in this fresh seed set), all-three pass was 0 except the ratio arms. Independent verifier v4 (replay-based, importing the training implementation) PASS 6/6 max diff 8.9e-16.

Fresh data seed `2026133000`, model seeds `2026133001–3006` (6 seeds). Ratio 2:1 arms: `W28` (reference), `W56`, `W56_SUBSET28` (W-gradient rows/cols ≥28 and c rows ≥28 masked to zero every update; frozen entries keep their deterministic init and zero Adam moments). Three tasks A→B→C at 2,000 updates each. Gate .01; CPU single thread/run.

## Results (medians over 6 seeds)

| Arm | A pass | B pass | C pass | Combined |
|---|---:|---:|---:|---:|
| RATIO_2_1_W28 | see analysis.json | | | |
| RATIO_2_1_W56 | see analysis.json | | | |
| RATIO_2_1_W56_SUBSET28 | see analysis.json | | | |

(The authoritative per-arm medians are in `analysis.json`; the verdict summary is: W56 < SUBSET28 and W28 ≤ SUBSET28.)

- **Frozen width tests:** `w56_better` = true; `capacity_effect` = true; `representation_effect` = false → `H06_WIDTH_CAPACITY_EFFECT`, `H06_WIDTH_NO_REPRESENTATION_EFFECT`, overall `H06_WIDTH_EFFECT_V1_NOT_SUPPORTED`.
- **Interpretation:** width56 helps because it has more trainable parameters; when the active count is matched to width28, the 56-dim representation gives no measurable gain. This resolves the v6 "capacity-consistent" caveat in favor of capacity. It does not by itself explain why even the best arm only passes all three gates in the ratio setting - that remains an open first-principles question. Toy proxy only; broad H06/R05/R12/H16/final targets NOT_VERIFIED.
- **Per-seed TaskB factor analysis** (`taskB_gate_by_seed` in analysis.json) is descriptive only.

## Verification and limits

Independent verifier `h06g10_verify_v4.py`: **PASS 6/6**, replay-based: it imports the frozen training implementation (`h06g10_runner_v3.run_episode`, which differs from the recorded v1 runner only in criteria/printing, with the training branch restored) and re-executes every arm/seed, matching replay counts, first TaskB-gate block, probe traces, final metrics, passes, checkpoints (max diff 8.9e-16) and the ledger(18 new, prior3089, cumulative3107). Pre-run manifest hashes and the 37-file archive (905,357 bytes) are checked. Preserved failures: `attempt1_runner_error.txt` (criteria referenced a v23 arm after all records were written), `attempt2_runner_error.txt` (reference rename leaked into the training branch; replayed via the restored v3). Limits: synthetic shared-basis three-task quadratic proxy, torch core width28/56 horizon6, 3 arms×6 fresh seeds, 6,000 updates per run, 9 parallel CPU workers, probe-state MDP; the subset arm tests a 28-dim learned subspace inside a 56-dim state (one operationalization of representation); verifier is replay-based rather than an independently written mirror (documented); no full circuit equivalence, cumulative-capability proof, language/KV-cache/scaled architecture, biological validation or economic movement cost; broad H06/R05/R12/H16/final-target claim NOT_VERIFIED.
