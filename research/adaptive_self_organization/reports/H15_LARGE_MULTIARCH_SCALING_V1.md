# H15/R16/R17 large-width multi-architecture tuned scaling pilot v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H15_LARGE_MULTIARCH_SCALING_V1.md`; experiment: `../experiments/h15_large_multiarch_scaling_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** overall **`H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED`** and **`H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`**; individual vs GRU/TF quality and param/MAC efficiency all NOT_SUPPORTED. Independent verifier PASS6/6 full training replay max diff0; new attempts78; cumulative ledger2,414.

Fresh data seed2026128800, model seeds2026128801–8803. Raw uniform[-1,1]^2 split train2048/val512/test2048; targets active times[1,3,5] horizon6: `trig` `[.5 sin(πu/2)cos(πv/2), .5 cos(πu/2)sin(πv/2), .5 sin(πu/2)sin(πv/2)]`; `radial` `[.5u/(1+u²), .5v/(1+v²), .5(u²−v²)/(1+u²+v²)]`. Models: ARC_N28/N56/N112 lr.001 fixed; GRU_H16/H32/H64 lr{.001,.003} val-selected; TF2L_D16/D32 (nhead2,ff32/64) lr{.001,.003} val-selected. batch32,Adam,clip1,6000 updates, eval500, gate all3 outputs NMSE≤.01, CPU single thread/run8 workers.78 runs all ok, no failures.

## Largest-scale comparisons (medians over3 seeds)

| Task | Model | Test pass | Median test mean | Params | MAC/ex | CPU s |
|---|---|---:|---:|---:|---:|---:|
| trig | ARC_N112 | 3/3 | 0.00018041 | 13,440 | 75,264 | 21.81 |
| trig | selected GRU_H64_LR0030 | 3/3 | **0.00011412** | 13,121 | 76,227 | 21.69 |
| trig | selected TF_D32_LR0030 | 3/3 | **0.00009418** | 17,409 | 98,784 | 37.38 |
| radial | ARC_N112 | 3/3 | 0.00028647 | 13,440 | 75,264 | 21.55 |
| radial | selected GRU_H64_LR0010 | 3/3 | **0.00010710** | 13,121 | 76,227 | 22.16 |
| radial | selected TF_D32_LR0010 | 3/3 | **0.00005721** | 17,409 | 98,784 | 39.47 |

- Validation selection: trig all GRU H16/H32/H64 LR0030, TF D16/D32 LR0030; radial GRU H16 LR0010,H32 LR0030,H64 LR0010, TF D16 LR0030,D32 LR0010.
- Criteria ARC_N112 vs selected GRU_H64: pass≥ true, NMSE≤ false both tasks, params≤ false (13440>13121), MAC≤ true (75264<76227) → quality false, param/MAC false both tasks. vs TF_D32: pass≥ true, NMSE≤ false, params≤ true (13440<17409), MAC≤ true (75264<98784) → quality false, param/MAC false (requires quality) both tasks. Overall quality and param/MAC efficiency NOT_SUPPORTED.
- **Scaling:** trig ARC N28 .00031823→N56 .00007802→N112 .00018041 (N56 best); radial N28 .00030533→N56 .00018021→N112 .00028647 (N56 best). GRU selected trig H16 .00016184→H32 .00006951→H64 .00011412; radial H16 .00038780→H32 .00011406→H64 .00010710. TF D16→D32 trig .00010011→.00009418; radial .00007188→.00005721. Slopes log NMSE vs log params: trig ARC−.213/GRU−.131, radial ARC−.022/GRU−.492; TF only2 points None. CPU confounded NumPy-vs-PyTorch; no efficiency/timing claim.
- **Interpretation:** at larger model scales/new tasks, ARC_N112 neither matches selected GRU_H64/TF_D32 quality nor exhibits monotone width scaling; ARC_N56 remains best ARC point on both tasks. Confirms prior mixed/negative H15 evidence against broad ARC superiority/efficiency; synthetic tasks only, broad H15/R16/R17/final targets NOT_VERIFIED.

## Verification and artifacts

- Independent verifier `src/h15lm_verify.py`: **PASS 6/6** (`experiments/h15_large_multiarch_scaling_v1/verification.json`):10 pre-run text hashes + dataset SHA256 `e2214467ae7fb95e87f38db5d6127ca81577bcd633299bfffacb9091e8b1ef25`; archive157 files/3,644,828 bytes full hashes(data1,records78,checkpoints78);78-run grid all ok; full6000-update training replay all78 runs in parallel workers matches histories, final val/test NMSE/pass max diff0, checkpoint max diff0, params/MAC, summary, validation selections, criteria, scaling and verdicts/ledger(78 new,prior2336,cumulative2414) recomputed.
- Code: `src/h15lm_freeze.py`, `src/h15lm_runner.py`, `src/h15lm_archive_manifest.py`, `src/h15lm_verify.py`, reused frozen `src/model_kernel_v1.py`/`h15_gru_model.py`/`h15_tf2_model.py`; config `configs/h15_large_multiarch_scaling_v1.json`; prereg `preregistration/H15_LARGE_MULTIARCH_SCALING_V1.md`; experiment `experiments/h15_large_multiarch_scaling_v1/`; external archive `~/ARC_Library/ARC_AOS_h15_large_multiarch_scaling_v1`.
- Limits: two new synthetic smooth tasks,3 fresh seeds,6000 updates,batch32, ARC fixed lr vs baseline2-point LR grid, widths ARC28/56/112/GRU16/32/64/TF d16/d32, CPU single-thread parallel runs/NumPy-vs-PyTorch timing confounded, 3-point(2-point TF) descriptive scaling only; no Mamba/RWKV/modern LLM, language/KV-cache, GPU/FLOP matching, theorem or broad H15/R16/R17/final-target claim.
