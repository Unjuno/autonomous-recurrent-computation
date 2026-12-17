# H11/R14/R15 synthetic story-QA reasoning with reinforcement-learning policy optimization v1

Status: **COMPLETE — `H11_STORY_RL_SCRATCH_NOT_SUPPORTED`, overall `H11_STORY_RL_NOT_SUPPORTED`; REINFORCE/A2C/PPO all `NOT_LEARNED`, supervised CE and CE→A2C hybrid each learned 2/3 seeds but failed frozen 3/3 validation gate; independent verifier PASS 6/6.** New learning attempts **15** (5 algorithms×3 fresh seeds); cumulative ledger **2,030** under user-authorized no-fixed-cap phase.

Fresh data seed2026127100, model seeds2026127101–7103. Same synthetic bAbI-like latest-location story-QA task as v1/v2 (4 persons/places, k facts, latest visit overwrites, question latest place of appearing person; 4-way place classification), train k=4 (L20,2048 rows), validation k=4 (L20,512), test k=4/6/8 (L20/28/36,1024 each). One minimal2-layer relative-bias Transformer d16/nhead2/ff32/max_rel8 + value head, params4,789, 6000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread, validation every500. 5 training algorithms×3 seeds=15 runs all `ok`.

| Algorithm | Val pass | Median val acc | Median test acc k4/L20 | k6/L28 | k8/L36 | Params | Median CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED_CE | 2/3 | 1.000 | 0.9990 | 0.9639 | 0.9053 | 4,789 | 45.72 | NOT_LEARNED |
| REINFORCE | 0/3 | 0.533 | 0.5400 | 0.4873 | 0.4316 | 4,789 | 48.11 | NOT_LEARNED |
| A2C | 0/3 | 0.516 | 0.5488 | 0.5020 | 0.4414 | 4,789 | 49.09 | NOT_LEARNED |
| PPO | 0/3 | 0.545 | 0.5400 | 0.4824 | 0.4297 | 4,789 | 114.61 | NOT_LEARNED |
| CE_A2C_HYBRID | 2/3 | 1.000 | 1.0000 | 0.9736 | 0.8418 | 4,789 | 48.03 | NOT_LEARNED |

- Gate requires final validation accuracy≥0.90 on all3 seeds; no algorithm achieved3/3. Per frozen criteria, all five are `NOT_LEARNED`, scratch RL verdict **`H11_STORY_RL_SCRATCH_NOT_SUPPORTED`**, overall **`H11_STORY_RL_NOT_SUPPORTED`**.
- **Success/failure nuance:** SUPERVISED_CE learned on seeds2026127102/7103 (val1.000/1.000, test k4~0.999–1.000, k6 .964–.973, k8 .905–.914) but seed2026127101 stayed near chance (val.469, k8 .380). CE_A2C_HYBRID learned on the same two seeds (val1.000, test k4 1.000,k6 .974–.978,k8 .842–.893) and failed seed2026127101 (val.533,k8 .398); it preserved the two successful supervised solutions but did not eliminate the seed failure. So hybrid did not stabilize the hard seed either.
- REINFORCE/A2C/PPO from scratch remained near chance accuracy (medians .516–.545 val; k8 .430–.441; four-class chance .25, but far below gate) with very large logit cross-entropy despite clipping (median val CE 4.85–5.75; PPO lowest of RL at4.85 but still failed). Binary correctness reward±contextual baseline with one sampled action per example provided insufficient/stable gradient on this 13-token reasoning toy over6000 updates. RL-from-scratch is not a drop-in fix here; supervised CE remains necessary in this pilot.
- Median test accuracies for SUPERVISED_CE/CE_A2C come from two successful seeds plus failed seed; median val acc listed1.000 masks 2/3 failures (see per-seed records). No aggregate support is claimed.
- PPO CPU~115s/run (2 epochs per batch) vs~45–49s other arms. Params4,789 all algorithms; value head in model counts included for CE/REINFORCE too though unused there.
- **Preserved failure:** frozen v1 runner contained a PPO-branch `else` SyntaxError introduced during pre-freeze edit and did not execute any training (`attempt1_runner_syntax_error.txt`). Frozen v1 runner/manifest unchanged; `h11srl_runner_v2.py` fixed PPO control flow only and executed the planned15 runs on same frozen dataset/config.

## Verification and limits

Independent verifier `h11srl_verify.py`: **PASS 6/6**. Pre-run manifest10 text files + dataset raw SHA256 `7d792ffe831f83f043484413540b045f2a7d7af9f860d90c40559d4afe3a0abd`; archive31 files /545,176 bytes full-hash checked (data1, records15, checkpoints15); 15-run grid all `ok`; replay validation/test accuracy and cross-entropy on all15 checkpoints max abs diff0; params, model verdicts, overall verdicts and ledger(15 new, prior2015, cumulative2030) recomputed. Limits: synthetic13-token latest-location story-QA toy,4 persons/places, trainL20/testL20/28/36, one minimal2-layer Transformer d16,3 fresh seeds,6000 updates, single lr0.003, batch64, one-sample-per-example policy-gradient algorithms, CPU only; no full PPO/GAE/RLHF, natural language, open-domain semantics/reasoning, scaled LLM, wall-clock efficiency or broad H11/R14/R15/final-target claim.
