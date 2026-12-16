# H03/R09 anomaly-triggered activation plasticity v1 — result report

Date: 2026-12-16 (Asia/Tokyo). Prereg: `../preregistration/H03_ANOMALY_PLASTICITY_V1.md`; experiment: `../experiments/h03_anomaly_plasticity_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H03_ANOMALY_PLASTICITY_NOT_SUPPORTED`; verifier PASS 7/7; new attempts 18; ledger 1,463/2000 (remaining 537).

Fresh data seed 2026124500, model seeds 2026124501–4503; width14 K1 A2, horizon6, 6000 updates total (phase1 1–3000 phase1 family; phase2 3001–6000 switched family), batch32, Adam lr0.001, CPU single thread. Dataset: train2048/val512/test2048/probe512. Model: dense W + per-neuron activation-shape c, fixed readout; `c` updated phase1 then controlled by arm in phase2; anomaly arm monitors fixed 512-row phase2 probe with mean NMSE threshold tau=0.05 every 25 steps (triggers `c` updates while above threshold, freezes below).

| Arm | Phase2 val pass | Phase2 test pass | Median phase2 test mean NMSE | Phase1 retention test pass | Median c update steps phase2 | Median CPU s |
|---|---:|---:|---:|---:|---:|---:|
| ALWAYS | 4/6 | 4/6 | 0.002846 | 0/6 | 3000 | 3.461 |
| FROZEN_PHASE2 | 0/6 | 0/6 | 0.09045 | 0/6 | 0 | 3.219 |
| ANOMALY_TRIGGERED | 0/6 | 0/6 | 0.017864 | 0/6 | 300 | 3.430 |

- Direction detail (test pass): ALWAYS polynomial→nonpolynomial 1/3, nonpolynomial→polynomial 3/3; FROZEN 0/3 and 0/3; ANOMALY 0/3 and 0/3.
- Trigger/freeze audit: all 6 ANOMALY runs triggered once (`trigger_events=1`), updated c for 150–875 phase2 steps, and then froze; audit passed. It improved median NMSE over FROZEN (0.0179 vs 0.0904) but failed quality gate (0/6 test pass) and was worse than ALWAYS (0.0179 vs 0.00285) and exceeded the 1.25×ALWAYS+1e-4 criterion. Prereg primary criteria: audit true, pass≥5/6 false, median criterion false, pass≥FROZEN true (0≥0) → NOT_SUPPORTED.
- Phase1 retention collapsed in all arms (median phase1 test NMSE 3.30 ALWAYS, 2.75 FROZEN, 3.04 ANOMALY; test pass 0/6 each): catastrophic forgetting of the pre-switch family, reported honestly and not part of the primary criterion.
- Verifier PASS 7/7: pre-run 8 hashes + dataset SHA `c2f64def…`, 37-file archive/584,826 bytes, 18-run grid/records, final phase2/retention quality and snapshot replay max abs diff 0 (≤1e-10), trigger/freeze audit, analysis/verdict/ledger recomputed. No script/verifier failure occurred for this study.
- Limits: one width14 K1 A2, two synthetic families, two switch directions, 3 fresh seeds, one fixed threshold tau=0.05 and probe interval25, 6000 updates, CPU only. This tests activation-coefficient re-adaptation only; not reward-driven circuit reorganization, specialist circuits, basis formation, or inference cost. Negative result does not rule out other anomaly detectors/architectures.
