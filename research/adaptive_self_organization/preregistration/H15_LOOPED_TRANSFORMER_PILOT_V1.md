# H15/R16 matched Looped-Transformer pilot v1 — preregistration

Status: fixed before any training. Date 2026-12-16 Asia/Tokyo. New separately
preregistered pilot. Bounded new learning attempts: **6** (2 models × 3 fresh
seeds); ledger 1,337 -> **1,343/2,000** (remaining 657).

## Scope

H15/R16 asks whether ARC has resource-efficiency superiority over a Looped
Transformer at equal quality on identical hardware. This is a **minimal
pilot** on one fresh synthetic task, not a comprehensive architecture
comparison: no Transformer/Mamba/RWKV/RNN sweep, no language, no GPU tuning,
no claims beyond this task/data/model seeds.

## Frozen models and data

- Fresh data seed `2026123000`; fresh model seeds `2026123001..3003`; task
  `polynomial` outputs at active times 2/4/6: `[0.5u², 0.5uv, 0.5u³]`; raw
  uniform[-1,1]², train 2048 / validation 512 / test 2048; batch 32, 6000
  updates, Adam lr 0.001, gradient norm clip 1.0, all-output gate NMSE <=0.01,
  single CPU thread (NumPy/OMP/OpenBLAS/MKL threads=1; torch.set_num_threads(1)).
- **ARC_A2_K1:** width 14, K1 A2 anchored cubic spline (`src/model_kernel_v1.py`),
  trainable W (196) + c (14×8=112) = 308 parameters; analytic dense MACs per
  example = 6×14² = 1,176 (activation/readout excluded).
- **LOOPED_TF:** sequence of N=14 tokens, d_model=4, one shared transformer
  block (single-head self-attention + residual/LayerNorm + MLP 4→8→4 GELU +
  residual/LayerNorm) looped 6 times; input scalar per token (h0[0]=u/2,
  h0[1]=v/2, others 0) projected 1→4 plus learned positional embedding 14×4;
  readout linear d_model→1 on the N-token mean after loop times 2/4/6 for the
  three outputs; trained with MSE normalized by train variance (same as ARC).
  Parameter count is recorded exactly; architecture module
  `src/h15_looped_transformer_model.py` is hashed in the pre-run manifest.
  Importantly it is a deliberately minimal baseline, not a tuned Transformer.
- Train both models for 6,000 updates per seed; validation every 500 updates;
  final test at 6000. Save final checkpoints/records externally with SHA256
  manifest; pre-run freeze hashes config/prereg/scripts/dataset before launch.

## Frozen decision rule

- Per-run success: status `ok`, final val and test all-output NMSE <=0.01.
- **Pilot verdict** `H15_PILOT_ARC_PARAM_EFFICIENT_SUPPORTED` iff
  ARC_A2_K1 final test pass count >= LOOPED_TF pass count **and** ARC median
  final mean test NMSE <= LOOPED_TF median **and** ARC stored trainable
  parameter count <= LOOPED_TF stored trainable parameter count; otherwise
  `H15_PILOT_ARC_PARAM_EFFICIENT_NOT_SUPPORTED`.
- Parameter count and analytic MAC estimates and measured CPU/wall are
  reported for both. CPU timing is implementation-confounded (NumPy vs
  PyTorch) and is not by itself an efficiency gate; no threshold is changed
  after outcomes.

## Limits

One synthetic task, three fresh seeds, 6,000 updates, one CPU thread, one
minimal untuned Looped-Transformer design; no equal-FLOP tuning, no
Transformer/Mamba/RWKV/RNN sweep, no language, no GPU, no statistical
inference over seeds. Positive/negative result is a narrow pilot only; H15/R16
full comparison and all final performance targets remain NOT_VERIFIED /
NOT_MEASURED. No specialist-circuit, basis, circuit-sharing or architecture-
superiority claim beyond this pilot.

## Artifacts

- `src/h15_freeze.py`, `src/h15_looped_transformer_model.py`, `src/h15_runner.py`,
  `src/h15_archive_manifest.py`, `src/h15_verify.py`,
  config `configs/h15_looped_tf_pilot_v1.json`.
- `experiments/h15_looped_tf_pilot_v1/`, report `reports/H15_LOOPED_TF_PILOT_V1.md`.
