# H11/R14/R15 story-QA reinforcement-learning policy optimization v1 — result report

Date: 2026-12-17 (Asia/Tokyo). Prereg: `../preregistration/H11_STORY_RL_V1.md`; experiment: `../experiments/h11_story_rl_v1/README.md`; ledger: `../HYPOTHESIS_LEDGER.md`.

**Verdict:** `H11_STORY_RL_SCRATCH_NOT_SUPPORTED` and overall `H11_STORY_RL_NOT_SUPPORTED`; all five algorithms `NOT_LEARNED` under frozen3/3 validation gate; independent verifier PASS 6/6; new attempts15; cumulative ledger2,030 under user-authorized no-fixed-cap phase.

Fresh data seed2026127100, model seeds2026127101–7103. Synthetic story-QA latest-location task (4 persons/places,k facts, question latest place4-way; trainL20/2048, valL20/512, testL20/28/36/1024). Minimal2-layer relative-bias Transformer d16/nhead2/ff32/max_rel8+value head, params4,789, 6000 updates,batch64,Adam lr.003,clip1,CPU single thread. 5 algorithms×3 seeds=15 runs all `ok`: SUPERVISED_CE; REINFORCE (binary correct reward, EMA baseline0.25 initial, entropy.01); A2C (contextual value-head baseline, critic coef.5); PPO (2 epochs, clip.2, critic coef.5, old-policy batch reuse); CE_A2C_HYBRID (1500 CE updates then4500 A2C).

## Results (medians over3 seeds)

| Algorithm | Val pass | Median val acc | Test acc k4/L20 | k6/L28 | k8/L36 | Params | CPU s | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| SUPERVISED_CE | 2/3 | 1.000 | 0.9990 | 0.9639 | 0.9053 | 4,789 | 45.72 | NOT_LEARNED |
| REINFORCE | 0/3 | 0.533 | 0.5400 | 0.4873 | 0.4316 | 4,789 | 48.11 | NOT_LEARNED |
| A2C | 0/3 | 0.516 | 0.5488 | 0.5020 | 0.4414 | 4,789 | 49.09 | NOT_LEARNED |
| PPO | 0/3 | 0.545 | 0.5400 | 0.4824 | 0.4297 | 4,789 | 114.61 | NOT_LEARNED |
| CE_A2C_HYBRID | 2/3 | 1.000 | 1.0000 | 0.9736 | 0.8418 | 4,789 | 48.03 | NOT_LEARNED |

- All algorithms failed all3 validation seeds≥.90 gate → all `NOT_LEARNED`; scratch RL NOT_SUPPORTED and overall NOT_SUPPORTED.
- Supervised CE and CE→A2C hybrid both solved seeds2026127102/7103 (test L36 .905/.914 and .842/.893) but both failed seed2026127101 (val.469/.533; L36 .380/.398). Hybrid preserved successful CE solutions yet did not fix the failing seed. Thus RL fine-tuning with CE warmstart did not stabilize training over CE alone.
- REINFORCE/A2C/PPO from scratch remained near chance accuracy (val medians .516–.545; L36 .430–.441) and produced very large cross-entropy (median val CE 4.85–5.75). PPO had lowest val CE among RL arms4.85 but still no learning. Sparse binary correctness reward with one sample/example/update was insufficient over6000 updates on this toy; RL from scratch did not rescue language-reasoning training.
- PPO 2 epochs per batch ~115s/run vs~45–49s others. Params4,789 all arms; value head counted but unused in CE/REINFORCE.
- **Preserved failure:** frozen v1 runner had PPO-branch `else` SyntaxError before any training (`attempt1_runner_syntax_error.txt`); frozen v1/manifest unchanged, `h11srl_runner_v2.py` fixed control flow only and executed15 runs on same frozen dataset/config.

## Verification and artifacts

- Independent verifier `src/h11srl_verify.py`: **PASS 6/6** (`experiments/h11_story_rl_v1/verification.json`): 10 pre-run text hashes + dataset SHA256 `7d792ffe831f83f043484413540b045f2a7d7af9f860d90c40559d4afe3a0abd`; archive31 files/545,176 bytes full hashes (data1, records15, checkpoints15); 15-run grid all `ok`; replay all validation/test accuracy+CE max diff0, params/verdicts/ledger(15 new, prior2015, cumulative2030) recomputed.
- Code: `src/h11_story_rl_model.py`, `src/h11srl_freeze.py`, `src/h11srl_runner.py`, `src/h11srl_runner_v2.py`, `src/h11srl_archive_manifest.py`, `src/h11srl_verify.py`, reused frozen`h11_kv_transformer_model.py`/`h11_assoc_model.py`; config `configs/h11_story_rl_v1.json`; prereg `preregistration/H11_STORY_RL_V1.md`; experiment `experiments/h11_story_rl_v1/`; external archive `~/ARC_Library/ARC_AOS_h11_story_rl_v1`.
- Limits: synthetic13-token latest-location story-QA toy,4 persons/places, trainL20/testL20/28/36, one minimal2-layer Transformer d16,3 fresh seeds,6000 updates, single lr.003,batch64, one-sample-per-example policy-gradient algorithms, CPU only; no full PPO/GAE/RLHF, natural language, open-domain semantics/reasoning, scaled LLM, wall-clock efficiency or broad H11/R14/R15/final-target claim. Broad remaining claims NOT_VERIFIED.
