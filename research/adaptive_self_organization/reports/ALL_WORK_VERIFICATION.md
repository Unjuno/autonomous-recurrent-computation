# Repository-wide work verification — 2026-12-16

Zero-new-learning integrity verification of published ARC-AOS artifacts. Script:
[`../src/verify_all_work.py`](../src/verify_all_work.py); machine-readable result:
[`ALL_WORK_VERIFICATION.json`](ALL_WORK_VERIFICATION.json).

## Result

**PASS 368/368 checks**, cumulative learning ledger **2,414** under explicit user-authorized no-fixed-cap phase (2026-12-17; prior self-imposed 2,000 cap superseded), `failed_checks=[]`.
This includes all completed studies through:

- `h08_autonomous_basis_v3` (15 runs, narrow transfer positive, broad H08/R07 NOT_VERIFIED)
- `h06_multitask_sharing_v1` (9 runs, NOT_SUPPORTED)
- `h10_rule_consistency_v3` (9 runs, task quality preserved but rule agreement NOT_IMPROVED; primary NOT_SUPPORTED)
- `h11_grammar_v1` (12 runs, ARC_W28 supported length generalization; selected Transformer LR missed by .002 under frozen validation tie; overall NOT_SUPPORTED)
- `h15_tuned_lstm_scaling_v1` (72 runs, verifier PASS 6/6; ARC_N56 beat selected LSTM_H32 on polynomial NMSE/params/MAC but lost nonpolynomial NMSE; overall quality and param/MAC NOT_SUPPORTED)
- `h11_story_qa_v1` (18 runs, verifier PASS 6/6; bAbI-like latest-location story-QA; all 6 models NOT_LEARNED under 3/3 validation gate; one selected-TF seed reached val 1.0 / L36 test .886 while two seeds failed; overall NOT_SUPPORTED)
- `h11_story_qa_v2` (18 fresh runs, verifier PASS 6/6; cross-entropy objective intervention; selected TF LR0030 2/3 seeds learned strongly with L36 .837/.900 but one seed failed, ARC near chance; still NOT_LEARNED under 3/3 gate; overall NOT_SUPPORTED)
- `h10_rotation_rule_v4` (12 runs, verifier PASS 6/6; 90-degree rotation-equivariant quadratic/Pythagorean rule proxy; primary ROT_EQUIV failed quality and rotation criteria though algebraic improved; exploratory ROT_JEPA improved quality/rotation but algebraic worsened; JEPA_EMA raised CKA while worsening rule errors; primary and combined NOT_SUPPORTED)
- `h06_partial_sharing_v2` (18 fresh runs, verifier PASS 6/6; shared-core plus task-specific low-rank corrections; primary PARTIAL_R2 narrowly supported: task pass6/6, median NMSE ratio0.8077≤1.25, params420 vs616, physical wiring62.18 vs92.13; R1/full failed quality and R4 failed resource threshold; attempt1 runner parse failure preserved and v2 reused9 valid runs)
- `r12_circuit_reuse_v2` (0 new learning; verifier v3 PASS 5/5; zero-learning neuron-ablation overlap re-analysis of 18 frozen H06 partial-sharing checkpoints; R2 profile overlap0.7916 vs dedicated0.6709 all3 seeds, shared-neuron criterion saturated12=12, source quality preserved → narrow R12_CIRCUIT_REUSE_V2_SUPPORTED; top4 Jaccard unchanged and coordinate-init control caveat; verifier failure logs preserved)
- `h15_tuned_transformer_scaling_v2` (54 fresh runs, verifier PASS 6/6; tuned 2-layer Transformer widths d8/d16/d24 with validation LR grid vs ARC widths14/28/56 on two tasks; ARC_N56 beats selected TF_D24 on polynomial quality/params/MAC but loses nonpolynomial quality; overall quality and param/MAC NOT_SUPPORTED; ARC_N28 best both tasks, non-monotone scaling; 3-point slopes recorded)
- `h08_autonomous_basis_v4` (15 fresh runs, verifier PASS 6/6; longer 10,000-update pretraining + strict control-validity requirement; shared_pretrain 6/6 task pass, disjoint Q control 5/6 still not fully learned; transfer ratios favored shared (.4855 vs scratch@1000, .1713 vs disjoint finetune, all3<1) but control_valid=false → H08_V4_TRANSFER_NOT_SUPPORTED_CONFOUNDED; not supported)
- `h10_reflection_rule_v5` (12 fresh runs, verifier PASS 6/6; final cap-exhausting study: reflection-equivariant cubic-harmonic/radial rule + temporal EMA-JEPA; all 4 arms failed quality gate 0/3; primary/exploratory NOT_SUPPORTED; temporal JEPA cut prediction MSE .174→.00024 but CKA fell .922→.338 and quality failed; reflection penalty cut reflection error ~3.2× but worsened task/algebraic residual)
- `rl_reward_provision_v1` (15 fresh runs in user-authorized post-cap phase, verifier PASS 6/6; meta-RL over 30 teacher-to-time assignments on two-teacher ARC training, REINFORCE/A2C/PPO vs fixed/greedy; median test NMSE FIXED .00082143, GREEDY .30229, REINFORCE .00018409, A2C .00019412, PPO .00032082; all RL arms 3/3 pass and beat fixed/greedy → narrow `RL_REWARD_PROVISION_SUPPORTED`; attempt1 selector shadowing failure preserved, v2 reused6 baselines and completed9 RL runs)
- `h11_story_rl_v1` (15 fresh runs, verifier PASS 6/6; RL policy optimization on story-QA latest-location reasoning; REINFORCE/A2C/PPO from scratch all NOT_LEARNED near chance, supervised CE and CE→A2C hybrid each solved2/3 seeds but failed3/3 validation gate; overall `H11_STORY_RL_NOT_SUPPORTED`; PPO-branch SyntaxError frozen file preserved, v2 fixed control flow only)
- `rl_reward_provision_v2` (15 fresh runs, verifier PASS 6/6; 3-teacher 120-assignment meta-RL scaling; FIXED_TIMES3/3 median .00113544, GREEDY1/3 .02844459, REINFORCE3/3 .00123106, A2C2/3 .00078968, PPO1/3 .04831374; REINFORCE/A2C beat greedy but not frozen fixed criteria because REINFORCE median slightly worse and A2C lost one pass; overall `RL_REWARD_PROVISION_V2_NOT_SUPPORTED`)
- `h06_rl_task_scheduling_v1` (15 fresh runs, verifier PASS 6/6; shared-model task scheduling actions trainA/trainB/joint; JOINT3/6 .00703896, ALTERNATE1/6 .11561837, REINFORCE3/6 .00587127 beats both, A2C/PPO equal JOINT .00703896; narrow overall `H06_RL_TASK_SCHEDULING_SUPPORTED` driven by REINFORCE only; ~16.6% median gain from brief early non-joint blocks on2/3 seeds)
- `h08_rl_basis_transfer_v5` (18 fresh runs, verifier PASS 6/6; RL scheduling during P1/P2 basis pretraining then P3 fine-tune; JOINT1/3 .00873418, ALTERNATE1/3 .01842198, REINFORCE1/3 .02016816, A2C1/3 .00873418 equals JOINT, PPO1/3 .02421454, SCRATCH3/3 .00168502 dominates; severe forgetting retention .68–4.27; overall `H08_RL_BASIS_TRANSFER_NOT_SUPPORTED`)
- `h15_tuned_gru_scaling_v1` (72 fresh runs, verifier PASS 6/6; ARC widths14/28/56 vs GRU hidden8/16/32×3 LRs validation-selected on two tasks; all selected LR0030; ARC_N56 vs selected GRU_H32 both3/3 but ARC worse NMSE poly .00008946>.00007109 and nonpoly .00071150>.00048237, params3584>3489 though MAC18816<19683; quality and param/MAC NOT_SUPPORTED; GRU monotone both tasks, ARC poly nonmonotone)
- `h11_twohop_relqa_v1` (12 fresh runs, verifier PASS 6/6; synthetic10-token two-hop relational composition QA trainL21/testL21/29/37; all4 models NOT_LEARNED valgate.90; Transformer partial val~.80/test k8 .588–.617 but below thresholds; ARC near chance .555/.580 val and decays to .44 k8; selected TF LR0010 by lower valCE; overall `H11_RELQA_KV_COMPARISON_NOT_SUPPORTED`)
- `r17_function_count_scaling_v1` (27 fresh runs, verifier PASS 6/6 with full training replay; ARC widths14/28/56×K1/2/3 outputs acquisition-time grid; all9 configs pass3/3 and median first-gate updates nondecreasing K1→3 at each width → narrow `R17_FUNCTION_COUNT_ACQUISITION_SUPPORTED`; width slope flat/coarse, final NMSE nonmonotonic, nested targets confound K/identity)
- `r17_multiarch_function_scaling_v1` (27 fresh runs, verifier v3 PASS 6/6 full replay; ARC_N28/GRU_H16/TF2L_D16×K1/2/3; all9 configs final pass3/3 but Transformer first-gate1000/750/750 nonmonotone while ARC500/750/750 and GRU250/500/500 monotone → `R17_ARCH_FUNCTION_COUNT_ACQUISITION_NOT_SUPPORTED`; K3 ARC best final NMSE, GRU fastest gate; runner/verifier failure logs preserved)
- `h11_twohop_relqa_curriculum_v2` (12 fresh runs, verifier PASS 6/6; one-hop→two-hop hybrid curriculum; all4 models NOT_LEARNED; TF LR0030 stage1 one-hop acc.995 but two-hop val.812/k8.604; TF LR0010 .773/.563 selected by lower valCE; ARC near chance; overall `H11_RELQA_CURRICULUM_KV_COMPARISON_NOT_SUPPORTED`)
- `h10_rl_rotation_rule_v6` (15 fresh runs, verifier v2 PASS 6/6 full evaluation replay; RL-adaptive λ_equiv scheduling among {0,0.1,0.5} on 90° rotation-rule proxy; all arms test pass3/3; REINFORCE and A2C satisfy quality/rotation/algebraic medians vs SUPERVISED → narrow `H10_RL_ROTATION_RULE_CONSISTENCY_SUPPORTED`; PPO NOT_SUPPORTED on exact rotation-median tie despite lowest algebraic error; fixed ROT_EQUIV failed quality/rotation; attempt1 runner key-name failure preserved, v2 fixed keys only)
- `h06_rl_movement_scheduling_v1` (18 fresh runs, verifier PASS 6/6 full evaluation replay; RL-scheduled L1 weight-movement cost μ∈{0,0.05,0.5} vs fixed free/mid/strong during sequential TaskA→TaskB learning; Phase1 TaskA learned but all18 runs catastrophically forgot TaskA (0/3 test pass each arm) while TaskB passed3/3 each arm; combined test medians FIXED_FREE .49429, MID .53947, STRONG .69771, REINFORCE .51972, A2C .71894, PPO .51972; REINFORCE/PPO beat MID/STRONG but not FREE, A2C lost all → `H06_RL_MOVEMENT_COST_SCHEDULING_NOT_SUPPORTED`; movement proximity did not preserve function)
- `h06_rl_rehearsal_scheduling_v1` (18 fresh runs, verifier PASS 6/6 full evaluation replay; three-task sequential A?B?C acquisition with RL-adaptive rehearsal blending current-only/equal-joint/current-weighted vs three fixed schedules; fixed equal-joint rescue combined test median .006579 and one seed all-three-pass vs current-only1.4588; all RL arms beat current-only/current-weighted but tied fixed equal-joint exactly ? `H06_RL_REHEARSAL_SCHEDULING_NOT_SUPPORTED`; policies mostly collapse to fixed equal-joint/current-weighted)
- `h11_relqa_cot_rl_v1` (12 fresh runs, verifier PASS 6/6 full training replay; two-hop relational QA with discrete intermediate-token chain-of-thought; teacher-forced process SUP_COT_TEACHER narrow SUPPORTED all3 seeds val final .984/mid .992 and test final k6/k8 .957/.898; direct SUP_FINAL NOT_LEARNED .783 val; RL_COT_PROCESS NOT_LEARNED 0/3; HYBRID_COT_RL solved2/3 seeds but failed gate on seed8403 ? overall `H11_RELQA_COT_RL_NOT_SUPPORTED`)
- `h11_relqa_mixed_cot_rl_v2` (12 fresh runs, verifier PASS 6/6 full training replay; fresh-seed two-hop CoT stabilization; SUP_TEACHER and old HYBRID_SWITCH both narrowly SUPPORTED all3 seeds test final k8 .900/.882, HYBRID prior seed failure not reproduced; new MIXED_CE_RL and no-RL control MIXED_CE_NO_RL failed gate0/3 near chance .55?.58 val ? overall `H11_RELQA_MIXED_COT_RL_NOT_SUPPORTED`)
- `h10_d4_rl_rule_scheduling_v1` (15 fresh runs, verifier PASS 6/6 evaluation replay max diff5.55e-17; four-view D4 dihedral quadratic rule proxy with RL-scheduled ?_equiv; A2C and PPO satisfy quality/equivariance/algebraic criteria vs SUPERVISED (PPO test .000272 vs .000767, equiv .000580 vs .001295, alg .000199 vs .000294); REINFORCE fails algebraic; fixed ?0.2 fails one seed gate ? narrow `H10_D4_RL_RULE_CONSISTENCY_SUPPORTED`)
- `r12_cumulative_circuit_reuse_v3` (18 fresh runs, verifier PASS 6/6 full evaluation+diagnostics replay max diff0; pretrain P1/P2 5000 + acquire P3 3000 under fixed current/equal-joint or RL scheduling + single-neuron ablation profiles; PRETRAIN_CURRENT gate500 vs scratch1250 but old tasks0/6; equal-joint retained6/6 and profile overlap .823/top4 Jaccard .467 but gate2500/P3 pass2/3; no arm satisfied acquisition+retention+circuit criteria ? `R12_CUMULATIVE_CIRCUIT_REUSE_V3_NOT_SUPPORTED`)
- `h15_large_multiarch_scaling_v1` (78 fresh runs, verifier PASS 6/6 full training replay max diff0; ARC widths28/56/112 vs GRU16/32/64 and TF d16/d32 validation-selected LRs on new trig/radial tasks; all configs pass3/3, but ARC_N112 loses median quality to selected GRU_H64 and TF_D32 on both tasks, ARC scaling nonmonotone N56 best; all quality/param-MAC efficiency verdicts NOT_SUPPORTED)

Prior independent verifier outputs were checked for recorded PASS states and re-checked against current frozen files and external archive manifests. No training or model replay is added by this verification script itself; recorded independent verification includes checkpoint replay for each study.

## What was verified

### 1. Original architecture unchanged

- `arc/core.py` LF-normalized text SHA256:
  `888561099e8b837e62ab6a4dcbfb1f060e6eb640fbb8ca42e8e1ea1989c54597` — matches original baseline hash and clean in git.
- Adaptive changes remain confined to the ARC-AOS study series; frozen manifests are not edited.

### 2. Frozen manifests and external archives

Every preregistered study's manifest text hashes are rechecked, and every external archive entry is rehashed against its committed `archive_manifest.csv` (data, records, checkpoints, preserved failures). The latest verified archive:

- `h15_tuned_lstm_scaling_v1`: 145 files / 1,388,533 bytes, dataset raw SHA256 `34596016c8b739507c3983cbccef6cb5bf20f069dd1edae5bff52a8e901f9989`, 9 pre-run text hashes, 72/72 `ok` records, replay max NMSE diff 0.
- `h11_story_qa_v1`: 37 files / 451,077 bytes, dataset raw SHA256 `a027e482611c37af16ef15346953c8f5b1cd8832ac5e17aa16ee27a8c5b8dbe9`, 10 pre-run text hashes, 18/18 `ok` records, checkpoint replay max logits diff 5.662e-7, KV cache bytes and state bytes rechecked.
- `h11_story_qa_v2`: 37 files / 451,367 bytes, dataset raw SHA256 `9fefa2ce771f91274ed0e24c55d947a68a0fd611fb0bc8d617abe7c720263569`, 10 pre-run text hashes, 18/18 `ok` records, checkpoint replay max diff 7.629e-6, KV cache/state bytes and cross-entropy rechecked.
- `h10_rotation_rule_v4`: 25 files / 184,706 bytes, dataset raw SHA256 `c77afb25113c4e9f0588d9e1f3b5641f0b73bcb140b645892a5f0bf31c0897bf`, 8 pre-run text hashes, 12/12 `ok` records, replay max abs diff 0 for quality/rotation/algebraic/CKA/JEPA metrics.
- `h06_partial_sharing_v2`: 37 files / 441,620 bytes, dataset raw SHA256 `cb0c0a813898908bb62d0614982be99a43025463d26c7689b2f1fcf7409c50f9`, 8 pre-run text hashes, 18/18 `ok` records, replay reconstructed partial matrices with max abs diff 0.
- `r12_circuit_reuse_v2`: zero new learning; local manifest 7 files hashed, source H06 archive manifest+37 files rehashed, all 18 source checkpoints replayed for neuron ablation profiles with max abs diff 0.
- `h15_tuned_transformer_scaling_v2`: 109 files / 1,881,767 bytes, dataset raw SHA256 `75a3f216319e53df7d1b66fa5eee527c0c9729283bc433567d7cb2cc8f0bf2df`, 9 pre-run text hashes, 54/54 `ok` records, replay max diff 9.374e-9, params/MAC/quality/selection/scaling rechecked.
- `h08_autonomous_basis_v4`: 31 files / 771,723 bytes, dataset raw SHA256 `316163b94f437b6680b1dbe6f6ded84aefef63344f7ed1f31f91afcb9c90d684`, 8 pre-run text hashes, 15/15 `ok` records, replay max diff 0, pretrain task-pass counts/control validity/ratios recomputed.
- `h10_reflection_rule_v5`: 25 files / 183,750 bytes, dataset raw SHA256 `645ded59e5e0ac6ce5b0b732c9eaecee121dc46788360fe60a9faadc6a1b1467`, 8 pre-run text hashes, 12/12 `ok` records, replay max diff 0, criteria/verdicts/ledger reconstructed.
- `rl_reward_provision_v1`: 40 files / 357,970 bytes, dataset raw SHA256 `851bc8a77bc5ff16870d241ae97f1619c9d6dd64412325b408ba627aafb24492`, 8 pre-run text hashes, 15/15 `ok` records, model/policy checkpoints hashed, independent replay of held-out evaluation trajectories and greedy policy actions max diff 0.
- `h11_story_rl_v1`: 31 files / 545,176 bytes, dataset raw SHA256 `7d792ffe831f83f043484413540b045f2a7d7af9f860d90c40559d4afe3a0abd`, 10 pre-run text hashes, 15/15 `ok` records, replay validation/test accuracy+CE max diff 0, params/verdicts/ledger rechecked.
- `rl_reward_provision_v2`: 40 files / 513,018 bytes, dataset raw SHA256 `15e2d92e1f9967a894378cc0b1261194268c4de9ea780bdf3de9b3e9ff81c1c9`, 8 pre-run text hashes, 15/15 `ok` records, independent replay of held-out evaluation trajectories/policy greedy actions/model updates max diff 0, criteria/verdicts/ledger rechecked.
- `h06_rl_task_scheduling_v1`: 40 files / 484,129 bytes, dataset raw SHA256 `cd9f57dbdb57668696cbdf8ca218ca50adafef882f58a8a921d2737e0f19811c`, 8 pre-run text hashes, 15/15 `ok` records, independent replay of held-out task-scheduling trajectories/model updates/policy greedy actions max diff 0, criteria/verdicts/ledger rechecked.
- `h08_rl_basis_transfer_v5`: 46 files / 622,875 bytes, dataset raw SHA256 `5edda0e6741d48fbe810560140ab4dad24bf1c62d19a3052c5356b698d8aface`, 8 pre-run text hashes, 18/18 `ok` records, independent replay of pretrain/fine-tune/scratch trajectories and policy greedy actions max diff 0, criteria/verdicts/ledger rechecked.
- `h15_tuned_gru_scaling_v1`: 145 files / 1,275,847 bytes, dataset raw SHA256 `e9c9fe158d22b7b9bdfabff5535f6b0ede9c6168e47044f06368e4770b223f9e`, 9 pre-run text hashes, 72/72 `ok` records, replay max NMSE diff 0 with params/MAC/pass/selection/scaling rechecked.
- `h11_twohop_relqa_v1`: 25 files / 361,764 bytes, dataset raw SHA256 `8beb1d9f221905272ba05f0ec9232f9dd4486a9ea59650b50c8f5aaa2069de85`, 10 pre-run text hashes, 12/12 `ok` records, replay max diff 0 with params/state/KV-cache/selection/verdicts rechecked.
- `r17_function_count_scaling_v1`: 55 files / 643,299 bytes, dataset raw SHA256 `c317ab99940c9c4aedfd68947f282166c27e06b337874aeaa4e95d80963bc627`, 8 pre-run text hashes, 27/27 `ok` records, independent full6000-update trajectory replay max diff 0, criteria/slopes/verdict/ledger rechecked.
- `r17_multiarch_function_scaling_v1`: 55 files / 701,867 bytes, dataset raw SHA256 `60559abd743f6f0b0e462a0f9215707cf78d51127dc4ffd4d8704701ac4774a9`, 10 pre-run text hashes, 27/27 `ok` records, independent full6000-update trajectory replay max diff 0, criteria/slopes/K3 stats/verdict/ledger rechecked.
- `h11_twohop_relqa_curriculum_v2`: 25 files / 384,326 bytes, dataset raw SHA256 `429a53f6a6ba66e6eb5c8da3c23f03964d72d353a32c6d6659bdfac76889a81b`, 10 pre-run text hashes, 12/12 `ok` records, replay max diff 0 with params/state/KV-cache/selection/verdicts rechecked.
- `h10_rl_rotation_rule_v6`: 40 files / 404,515 bytes, dataset raw SHA256 `5dffffdb87779c21b8fb3857d9e892315880952fff42d967235c3af2737c1975`, 8 pre-run text hashes, 15/15 `ok` records, independent full evaluation-episode replay from model/policy checkpoints max diff 0, criteria/verdicts/ledger rechecked.
- `h06_rl_movement_scheduling_v1`: 46 files / 599,194 bytes, dataset raw SHA256 `a85e6f507e8722c701fb7bd9c24116f65325ae6791ea699254697881619211cb`, 8 pre-run text hashes, 18/18 `ok` records, independent full evaluation-episode replay from model/policy checkpoints max diff 0, criteria/verdicts/ledger rechecked.
- `h06_rl_rehearsal_scheduling_v1`: 46 files / 690,258 bytes, dataset raw SHA256 `72c21319726d9478b4568a006af4c4d6f51727fcebccb9e5faac1d9d6b10dac5`, 8 pre-run text hashes, 18/18 `ok` records, independent full evaluation-episode replay from model/policy checkpoints max diff 0, criteria/verdicts/ledger rechecked.
- `h11_relqa_cot_rl_v1`: 25 files / 487,629 bytes, dataset raw SHA256 `fee30057c1f3cc1e8ec22778f68a60845b64b948aa68d377cf5d960c497547c7`, 11 pre-run text hashes, 12/12 `ok` records, independent full 6000-update training replay max diff 0, summary/verdicts/ledger rechecked.
- `h11_relqa_mixed_cot_rl_v2`: 25 files / 485,296 bytes, dataset raw SHA256 `45caea74253007ef294ddd5abedfc643201adc89ca1824e1c0df7fa195a1b5f2`, 11 pre-run text hashes, 12/12 `ok` records, independent full 6000-update training replay max diff 0, summary/verdicts/ledger rechecked.
- `h10_d4_rl_rule_scheduling_v1`: 40 files / 313,536 bytes, dataset raw SHA256 `f33c43e97b1e3293973b52464d00271199e67d0030ca9c94b94470515a59cc35`, 8 pre-run text hashes, 15/15 `ok` records, evaluation replay max diff 5.55e-17, criteria/verdicts/ledger rechecked.
- `r12_cumulative_circuit_reuse_v3`: 46 files / 671,698 bytes, dataset raw SHA256 `74a24307b57c21a5bb2a9bb377bae02812f8871370bc9c234757590aba8b29a9`, 8 pre-run text hashes, 18/18 `ok` records, full evaluation+neuron-ablation diagnostics replay max diff0, criteria/verdicts/ledger rechecked.
- `h15_large_multiarch_scaling_v1`: 157 files / 3,644,828 bytes, dataset raw SHA256 `e2214467ae7fb95e87f38db5d6127ca81577bcd633299bfffacb9091e8b1ef25`, 10 pre-run text hashes, 78/78 `ok` records, full 6000-update training replay max diff0, validation selection/criteria/scaling/verdicts/ledger rechecked.

### 3. Independent verifier results, ledger arithmetic and links

- All recorded verifications PASS; latest verifier results (`h15_large_multiarch_scaling_v1`, `r12_cumulative_circuit_reuse_v3`, `h10_d4_rl_rule_scheduling_v1`, `h11_relqa_mixed_cot_rl_v2`, `h11_relqa_cot_rl_v1`, `h06_rl_rehearsal_scheduling_v1`, `h06_rl_movement_scheduling_v1`, `h10_rl_rotation_rule_v6`, `h11_twohop_relqa_curriculum_v2`, `r17_multiarch_function_scaling_v1`, `r17_function_count_scaling_v1`, `h11_twohop_relqa_v1`, `h15_tuned_gru_scaling_v1`, `h08_rl_basis_transfer_v5`, `h06_rl_task_scheduling_v1`, `rl_reward_provision_v2`, `h11_story_rl_v1`, `rl_reward_provision_v1`, `h10_reflection_rule_v5`, `h08_autonomous_basis_v4`, `h15_tuned_transformer_scaling_v2`, `r12_circuit_reuse_v2`, `h06_partial_sharing_v2`, `h10_rotation_rule_v4`, `h11_story_qa_v2`, `h11_story_qa_v1`, `h15_tuned_lstm_scaling_v1`, `h11_grammar_v1`) independently recomputed summaries, selections, verdicts and ledger increments.
- Ledger counts re-derived from archive `records/` manifests plus zero-learning studies = **2,414 cumulative** under explicit user-authorized no-fixed-cap phase (prior 2,000 cap superseded); STATUS counts, verdict fields, JSON parseability and Markdown relative links checked.
- `failed_checks` is empty; all study READMEs and result reports are linked.

## Honest boundary

This verification checks **artifact integrity, recorded/independent verifier results, hashes, ledger arithmetic and documentation links**. It does not add new scientific evidence beyond the frozen experiments. Broad claims remain **NOT_VERIFIED**: H08/R07 autonomous basis formation, broader H10/R11 ARC-JEPA/computation-rule agreement, H11/R14/R15 natural language/semantics/reasoning/stronger KV-cache capability, full tuned H15/R16/R17 multi-architecture and scaling laws, H06/R05 movement-cost/circuit sharing, complete circuit-level R12 cumulative reuse, and all final performance targets. RL reward-provision v1 is a narrow synthetic positive proxy; v2 and RL story-QA are negative; H06 RL task scheduling is a narrow REINFORCE-only positive proxy; H10 RL rotation-rule scheduling v6 is a narrow REINFORCE/A2C positive proxy (PPO tied strict rotation median; fixed penalty failed quality/rotation); H06 RL movement-cost scheduling v1 is negative with catastrophic TaskA forgetting across all arms; H06 RL rehearsal scheduling v1 is negative with fixed equal-joint replay outperforming current-only but RL tying the fixed equal-joint median; H11 two-hop CoT RL/hybrid v1 has narrow teacher-forced process-supervision positive but RL/hybrid overall negative (hybrid 2/3 seeds, scratch 0/3); H11 mixed CoT v2 is negative for sampled-chain mixed CE+RL (0/3) while fresh-seed SUP_TEACHER and switch HYBRID both supported3/3; H10 D4 four-view RL rule scheduling v1 is a narrow A2C/PPO positive with REINFORCE failing algebraic criterion; R12 cumulative circuit reuse v3 is negative overall (pretraining accelerates new task only without retention; rehearsal retains old tasks with high ablation overlap but slows acquisition); H15 large multiarchitecture scaling v1 is negative overall (all gates pass but ARC_N112 loses quality to selected GRU/TF on new tasks and ARC scaling is nonmonotonic); H08 RL basis transfer v5 is negative; H15 tuned GRU scaling is negative; H11 two-hop relational QA is negative with partial Transformer learning; one-hop→two-hop curriculum v2 is also negative; R17 function-count acquisition scaling is a narrow positive proxy; multi-architecture function-count scaling is negative due Transformer nonmonotonic gate timing. The prior self-imposed 2,000-run cap is superseded by explicit user authorization (2026-12-17; no fixed learning budget; local PC free), so the ledger continues cumulatively without a fixed cap.

## Reproduction

From `C:\Users\junny\ARC`:

```powershell
python research\adaptive_self_organization\src\h15lm_verify.py
python research\adaptive_self_organization\src\r12v3_verify.py
python research\adaptive_self_organization\src\h10d4_verify.py
python research\adaptive_self_organization\src\h11mct_verify.py
python research\adaptive_self_organization\src\h11cot_verify.py
python research\adaptive_self_organization\src\h06rr_verify.py
python research\adaptive_self_organization\src\h06rlm_verify.py
python research\adaptive_self_organization\src\h10rl_verify_v2.py
python research\adaptive_self_organization\src\h11rc_verify.py
python research\adaptive_self_organization\src\h17m_verify_v3.py
python research\adaptive_self_organization\src\h17f_verify.py
python research\adaptive_self_organization\src\h11rel_verify.py
python research\adaptive_self_organization\src\h15gsc_verify.py
python research\adaptive_self_organization\src\h08rl_verify.py
python research\adaptive_self_organization\src\h06rl_verify.py
python research\adaptive_self_organization\src\rlrp2_verify.py
python research\adaptive_self_organization\src\h11srl_verify.py
python research\adaptive_self_organization\src\rlrp_verify.py
python research\adaptive_self_organization\src\h10ref_verify.py
python research\adaptive_self_organization\src\h08d_verify.py
python research\adaptive_self_organization\src\h15tfs_verify.py
python research\adaptive_self_organization\src\r12c2_verify_v3.py
python research\adaptive_self_organization\src\h06ps_verify.py
python research\adaptive_self_organization\src\h10rot_verify.py
python research\adaptive_self_organization\src\h11sq2_verify.py
python research\adaptive_self_organization\src\h11st_verify.py
python research\adaptive_self_organization\src\h15lsc_verify.py
python research\adaptive_self_organization\src\verify_all_work.py
```
