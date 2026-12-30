# SC-00 inventory: current language-model implementations and sequential state paths

Commit audited: `7807a8c58f9f5f5f9448be89137221525f3eb74d` (2026-12-31).
Scope: current-main language models and sequence variants only; no training was
run for this inventory. Original ARC (`arc/core.py`) is unchanged.

## 1. Pure Original ARC language/sequence pipelines (packed one-shot input)

These use fixed one-shot input into coords 0.. with the frozen dense shared W,
fixed phi activation and fixed readout; no token-by-token carried state.

| path | input/data protocol | recurrence/readout | sequential prefix carry? |
|---|---|---|---|
| `research/arc_language_scale_v1/language_data_ctx8.py` | TinyShakespeare top15+unk vocab16; context8 windows; 4-bit code per token → 32 bits in initial coords 0..31 (`arc_inputs_from_ids`, lines 84-92) | — | No: packed window is one initial state |
| `research/arc_language_scale_v1/train_arc_language_gpu.py` + `arc_core_torch.py` | same context8 data; one-shot x[B,N] | `rollout_torch` runs `horizon` updates from x and reads fixed differential at selected times (lines 32-44) | No |
| `research/arc_tinystories_prefix128_v1/tinystories_data_prefix128.py` | real TinyStories prefix128 fresh16MiB slice; context8; bits→coords0..31; `make_windows`/`make_eval_windows` lines 96-107; `arc_inputs_from_ids` lines 127-134 | — | No |
| `research/arc_tinystories_prefix128_v1/train_arc_ts_gpu.py` + `arc_core_torch_fast.py` | same context8; full-epoch batch4096×4096; codebook output bits | `rollout_torch` one-shot; `nll_loss_torch` over fixed times | No |
| `research/arc_tinystories_prefix128_v1/train_tf_ts.py` | *derived baseline*, causal GPT on length-19 padded context8 sequences (`pad_batch` lines 127-133; `CausalGPT.forward` lines 93-97) | Transformer attention over packed sequence | No recurrent carry; standard causal attention |
| `research/arc_lm/arc_lang_compliant_v15.py` | TinyShakespeare context1/2/3/4/8; `make_pairs` lines 94-105 concatenates context one-hots into initial width `vocab*context` (+ optional constant padding) | frozen kernel one-shot readout at bits times (`predict_bits` lines 131-135) | No |
| `research/arc_sequence_scale_v1/sequence_scale_pilot.py` | length6/10 copy/reverse/swap; symbols placed once in coords0..L-1 (lines 103-116) | `rollout` from `arc/core.py`; outputs read at L times | No |
| `research/arc_seq_longer_v1/long_sequence_pilot.py` | length16; symbols once in non-readout slots (lines 38, 105-116) | same pure ARC one-shot rollout | No |

Related pure-ARC audio/other task studies also pack task instances into the
initial state by construction; they do not supply a sequential-prefix API.

## 2. Existing derived sequential-carry language models (NOT Original ARC)

These already carry a hidden state h across tokens, but add learnable
embeddings/output heads and/or use GELU or A2 learned spline corrections. They
do not implement fixed-input-map `phi(W h + B x)` with frozen Original ARC W/phi
and do not expose a prefix-state cache/continuation split API.

| path | state transition | extra learned modules | data / loop |
|---|---|---|---|
| `research/arc_lm/arc_lm_v1.py` (`ARCLM`, lines 53-76) | per token: `h = h + emb(token)` then k_steps `h = gelu(h W.T)`; logits `head(h)`; fixed readout probe | `nn.Embedding`, `nn.Linear` head, GELU; W learned | TinyShakespeare char LM, batched sequences, fresh h=0 each sequence; no detach/TBPTT |
| `research/arc_lm/arc_lm_v2.py` (`ARCLM_A2`, lines 73-101) | same carry with phi0 + learned A2 spline c | embedding, head, learned c | same; verified vs frozen NumPy A2 kernel |
| `research/arc_lm/arc_step_lm_v1.py` (`ARCStepLM`, lines 28-61) | per token: `h = h + emb`; inner steps `h = gelu(h W.T + feedback*bit*u)`; output bit fed back | embedding, c, head, fixed feedback vector u | TinyShakespeare, h carried across sequence, resets per sampled sequence |
| `research/arc_lm/arc_step_lm_v2.py` | same as v1 + optional spectral-norm constraint | same | same |
| `research/arc_lm/arc_step_lm_bytes_v1.py`, `arc_step_lm_bytes_arch_v1.py`, `arc_step_lm_bytes_hp_v1.py`, `arc_step_lm_bytes_cosine_v1.py`, `arc_step_lm_bytes_distill_v1.py` | step-loop byte/sequence carry variants | embeddings/heads/modifications | derived bytes/enwik8 studies |
| `research/arc_lm/decoupled_step_lm_v1.py`, `dense_io_step_lm_v1.py`, `gated_diag_step_lm_v1.py`, `linear_attn_step_lm_v1.py`, `lowrank_mm_step_lm_v1.py`, `multi_matrix_step_lm_v1.py`, `shifted_block_step_lm_v1.py`, `structured_step_lm_v1.py`, `kron_step_lm_v1.py` | per-token carried step-loop variants with structural/gating/injection changes | embeddings/decoders/gates/etc. | derived architecture sweeps; all reset state per training window; no fixed-Original-ARC prefix carry test |
| `research/arc_lm/context_extrapolation_*`, `eval_*_context_*`, `streaming_eval_v1.py` | evaluation/continuation over carried derived step LM states | uses derived models above | evaluate long context/streaming; not pure Original ARC |

Relevant audit notice: `research/arc_lm/README.md` lines 3-9 and
`research/arc_lm/AUDIT_ORIGINAL_ARC_DEVIATIONS.md` classify these as derived
architectures, not Original ARC.

## 3. Duplicates / gaps identified

- **No duplicate of the planned primary candidate**: no current script implements
  `h_t = phi(W h_{t-1} + B x_t)` (or `phi(W(h_{t-1}+Bx_t))`) with frozen
  Original ARC `W`/`phi`, fixed input map `B`, fixed readout, and exact prefix
  state save/continue; pure ARC language scripts pack all context tokens into
  one initial state.
- **Sequential carry concept already exists only in derived models** (`arc_lm_v1`,
  `arc_step_lm_v1`, and step-LM derivatives): these establish that token-by-token
  carry is implemented in derived training loops, but they reset state per
  sequence, have no prefix split/extend API, and add learned embeddings/heads
  (and GELU/A2 corrections), so they cannot be used as evidence for the frozen
  Original ARC sequential interface.
- **Data splits/configs to reuse**: TinyStories prefix128 fresh slice is exactly
  recorded in `research/arc_tinystories_prefix128_v1/tinystories_data_prefix128.py`
  (bytes64-128MiB of 128MiB prefix, context8, train16,777,216 windows, eval8192;
  SHA256 verified). TinyShakespeare context8 is in `language_data_ctx8.py`.
- **Correctness gap**: neither derived nor pure scripts test prefix-composition
  equivalence at state level for every split with serialization/FP32-FP64; SC-AB02
  supplies that missing correctness control.
- **Training/eval gap**: no controlled comparison of packed-prefix one-shot
  baseline vs sequential reset/replay vs sequential carry at identical frozen
  ARC weights and matched tokens/data; no B fixed/learned/pre-state comparison;
  no autonomous-step branch/commit test; no state-ablation causal test for pure
  Original ARC.

## 4. Consequence for next SC work

Proceed with separate derived sequential-interface scripts (not presented as
Original ARC) using the existing data splits and exact frozen `phi`; first verify
SC-AB02 equivalence, then SC-AB01/03/04/05/06/07/08/09 under matched budgets.
Do not overwrite or re-label existing derived `arc_lm` results.
