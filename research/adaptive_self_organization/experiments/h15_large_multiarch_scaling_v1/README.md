# H15/R16/R17 large-width multi-architecture tuned scaling pilot v1

Status: **COMPLETE — overall `H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED` and `H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`. All 78 runs `ok` and all configurations pass test gate3/3; largest ARC_N112 loses median NMSE quality to validation-selected GRU_H64 and TF_D32 on both new tasks (trig/radial); ARC_N56 is actually best ARC on both tasks while N112 regresses. Independent verifier PASS 6/6 full training replay max diff0.** New learning attempts **78** (13 configurations×2 fresh tasks×3 fresh seeds); cumulative ledger **2,414** under user-authorized no-fixed-cap phase.

Fresh data seed `2026128800`, model seeds `2026128801–8803`. Raw uniform[-1,1]^2 split train2048/validation512/test2048; targets active times `[1,3,5]` horizon6:
- `trig`: `[0.5 sin(πu/2)cos(πv/2), 0.5 cos(πu/2)sin(πv/2), 0.5 sin(πu/2)sin(πv/2)]`
- `radial`: `[0.5u/(1+u²), 0.5v/(1+v²), 0.5(u²−v²)/(1+u²+v²)]`
Models: ARC_N28/N56/N112 K1 A2 lr0.001 fixed; GRU_H16/H32/H64 `GRUBaseline` lr∈{.001,.003} validation-selected; TF_D16/D32 `Transformer2LBaseline` nhead2/ff32/64 lr∈{.001,.003} validation-selected. batch32,Adam,clip1,6000 updates,eval500,gate all3 outputs NMSE≤.01,CPU single thread per run with8 parallel workers. 78 runs all `ok`, no failures.

## Largest-scale comparisons (medians over3 seeds)

| Task | Model | Test pass | Median test mean | Params | MAC/ex | CPU s |
|---|---|---:|---:|---:|---:|---:|
| trig | ARC_N112 | 3/3 | 0.00018041 | 13,440 | 75,264 | 21.81 |
| trig | selected GRU_H64_LR0030 | 3/3 | **0.00011412** | 13,121 | 76,227 | 21.69 |
| trig | selected TF_D32_LR0030 | 3/3 | **0.00009418** | 17,409 | 98,784 | 37.38 |
| radial | ARC_N112 | 3/3 | 0.00028647 | 13,440 | 75,264 | 21.55 |
| radial | selected GRU_H64_LR0010 | 3/3 | **0.00010710** | 13,121 | 76,227 | 22.16 |
| radial | selected TF_D32_LR0010 | 3/3 | **0.00005721** | 17,409 | 98,784 | 39.47 |

- **Validation-selected LR:** trig GRU H16/H32/H64 all LR0030, TF D16/D32 both LR0030; radial GRU H16 LR0010,H32 LR0030,H64 LR0010, TF D16 LR0030,D32 LR0010.
- **Frozen criteria ARC_N112 vs selected**:
  - vs GRU_H64: pass count≥ true both tasks, median NMSE≤ false both tasks, params≤ false (13,440>13,121), MAC≤ true (75,264<76,227), quality false and param/MAC efficiency false both → `H15_LARGE_ARC_VS_GRU_QUALITY_NOT_SUPPORTED`, `...PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
  - vs TF_D32: pass count≥ true, median NMSE≤ false, params≤ true (13,440<17,409), MAC≤ true (75,264<98,784), quality false and param/MAC efficiency false (criterion requires quality) both → `H15_LARGE_ARC_VS_TF_QUALITY_NOT_SUPPORTED`, `...PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
  - Overall `H15_LARGE_MULTIARCH_ARC_QUALITY_NOT_SUPPORTED` and `H15_LARGE_MULTIARCH_ARC_PARAM_MAC_EFFICIENCY_NOT_SUPPORTED`.
- **ARC scaling nonmonotonic:** trig ARC_N28 .00031823 → N56 **.00007802** → N112 .00018041; radial N28 .00030533 → N56 **.00018021** → N112 .00028647; N56 best ARC on both, N112 worse. GRU selected trig H16 .00016184→H32 **.00006951**→H64 .00011412 (nonmonotone); radial H16 .00038780→H32 .00011406→H64 **.00010710** (monotone). TF D16→D32 trig .00010011→.00009418; radial .00007188→.00005721.
- **Descriptive slopes log NMSE vs log params** (3 points ARC/GRU, 2-point TF ratio only): trig ARC −.213/GRU −.131/TF None; radial ARC −.022/GRU −.492/TF None. CPU confounded NumPy-vs-PyTorch; no efficiency/timing claim.
- **Interpretation:** even at larger scale with new tasks, ARC_N112 neither matches selected GRU_H64/TF_D32 quality nor shows monotone width scaling; ARC_N56 remains best ARC point here. Supports prior H15 mixed/negative evidence against broad ARC efficiency/superiority; synthetic tasks only, broad H15/R16/R17/final targets NOT_VERIFIED.

## Verification and limits

Independent verifier `h15lm_verify.py`: **PASS 6/6**. Pre-run manifest10 text hashes+dataset SHA256 `e2214467ae7fb95e87f38db5d6127ca81577bcd633299bfffacb9091e8b1ef25`; archive157 files / 3,644,828 bytes full hashes(data1,records78,checkpoints78);78-run grid all `ok`; verifier replays full6000-update training trajectories all78 runs in parallel workers, matches per-500 validation histories, final val/test NMSE/pass max diff0, checkpoint tensors max diff0, params/MAC, summary, validation selections, criteria, scaling and verdicts/ledger(78 new,prior2336,cumulative2414) recomputed. Limits: synthetic smooth tasks(trig,radial),3 fresh seeds,6000 updates,batch32, ARC fixed lr vs baseline2-point LR grid, widths ARC28/56/112/GRU16/32/64/TF d16/d32, CPU single-thread parallel runs NumPy-vs-PyTorch timing confounded, 3-point(2-point TF) descriptive scaling only; no Mamba/RWKV/modern LLM, language/KV-cache, GPU/FLOP matching, theorem or broad H15/R16/R17/final-target claim.
