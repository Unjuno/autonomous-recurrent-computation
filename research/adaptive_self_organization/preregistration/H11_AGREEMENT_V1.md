# H11/R14/R15 subject-agreement long-context recall with tuned KV-cache Transformer v1 — preregistration

Status: fixed before training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered bounded pilot. Bounded new learning attempts **15** (2 ARC
widths + 3 Transformer LR candidates =5 models ×3 fresh seeds); ledger
1,661 -> **1,676/2,000** (remaining 324).

## Scope

A more natural-language-like long-context agreement/retention task:
vocabulary 10 = subject tokens0..3, filler tokens4..7, `SUBJ_MARK=8`,
`VERB_MARK=9`. Sequence length L: `[SUBJ_MARK, S, F_1, ..., F_{L-3}, VERB_MARK]`
where S is a subject token in {0..3} and fillers are uniform from {4..7}; target
at the final VERB_MARK position is the 4-class subject value S. Train length
L=8; test lengths L=8,16,32,64 (long-range retention across growing filler
distance). Compare fixed-state ARC token-I/O (widths14/28, no KV cache) vs a
minimal causal Transformer LM with learned relative-position bias and real
incremental KV cache, tuned over 3 LR candidates on validation. Synthetic toy
agreement task; not natural language, semantics, reasoning, or a scaled LLM.

## Frozen design

- Fresh data seed `2026125600`; fresh model seeds `2026125601..5603`; vocab10;
  deterministic sampling by NumPy default_rng(data_seed): first S uniform0..3,
  each filler uniform4..7; train2048/val512 at L=8, test1024 per L in
  [8,16,32,64]; dataset raw SHA256 in pre-run manifest.
- Models (5×3=15 runs), logits at final position (after consuming VERB_MARK)
  vs one-hot target subject class:
  - `ARC_W14`, `ARC_W28`: existing `MarkovTokenRNN` fixed-state dense W, learned
    token embedding E 10×width, fixed 4-class readout pairs; params336/1064;
    5000 updates, batch64, Adam lr0.003, clip1.0, CPU single thread.
  - `TFKV_D16_LR0003`, `_LR0010`, `_LR0030`: existing causal Transformer LM
    with learned relative-position bias max_rel8 (token embedding vocab10,
    2 pre-LN attention/MLP blocks d_model16 nhead2 ff32, no absolute positional
    encoding, 4-class value head via `CausalTransformerValueLM`; params
    recorded exactly; real incremental KV cache), 5000 updates, batch64, Adam
    lr {0.0003,0.001,0.003}, clip1.0, CPU single thread.
- Validation every 500; gate val accuracy>=0.90. Checkpoints/records external
  with archive manifest; independent verifier replays all 15 checkpoints,
  accuracy/MSE at all lengths, params, KV-cache tensor bytes via real cached
  forward at each test length (batch1 one sequence; cached-vs-full logits max
  diff<=1e-5), fixed ARC state bytes width×4, selection/verdicts/ledger.
- **Validation-only LR selection:** among the three Transformer LRs choose
  highest final validation pass count (n/3), then higher median final
  validation accuracy, then fixed config order LR0003,LR0010,LR0030. Test
  never used for selection.
- **Verdicts (fixed):** each ARC width learned iff all 3 seeds val acc>=0.90;
  SUPPORTED iff learned and median test accuracy meets all thresholds
  L16>=0.90, L32>=0.85, L64>=0.80; else NOT_SUPPORTED/NOT_LEARNED. Selected
  Transformer model same rule (learned/SUPPORTED/NOT_SUPPORTED).
  `H11_AGREEMENT_KV_COMPARISON_SUPPORTED` iff selected Transformer is SUPPORTED
  and at least one ARC width is SUPPORTED; else
  `H11_AGREEMENT_KV_COMPARISON_NOT_SUPPORTED`. Report all LR candidates,
  selection, metrics, memory bytes, CPU; no threshold changes after outcomes.

## Limits

Synthetic10-token subject-agreement retention toy, train L8/test L8–64, two
small ARC widths, one minimal 2-layer relative-bias Transformer architecture
with 3 LR candidates, 3 fresh seeds, CPU only; measured tensor bytes
implementation-specific, no wall-clock efficiency/natural language/semantics/
reasoning/scaled Transformer or broad H11/R14/R15/final-target claim.
Remaining 324/2000 attempts.

## Artifacts

`src/h11ag_freeze.py`, `src/h11ag_runner.py`, `src/h11ag_archive_manifest.py`,
`src/h11ag_verify.py`, config `configs/h11_agreement_v1.json`,
`experiments/h11_agreement_v1/`, `reports/H11_AGREEMENT_V1.md`.
