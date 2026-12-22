# GPU Control, 2026-12-23 JST
GPU source pinned at 1e695a4be86251a0037b20d85865d4cc90dc69a7. GitHub linked, registered. Main ba166618 had no manifest. First private draft rejected for checkpoint location. Repository [contract](../../.gpu-control/experiment.json) and [lock](gpu.lock) accepted for planning. Checked against [contract source](https://github.com/Unjuno/gpu-control/blob/3c4640a939c50f1e1fde318e3d463651b684735a/sites/gpu-control-sites/worker/training_contract.js).
Command python research/parallel_superposition/smoke.py with GPU_CONTROL_OUTPUT_DIR set by provider. Python 3.12 Linux x86_64, CUDA 12 runtime and compatible driver required. Managed invocation imports CuPy and requires a CUDA device. Report metrics.json and checkpoints/checkpoint.npz. Three batched models, 20 SGD steps, fixed synthetic inputs, save every 5 steps. No remote resume guarantee. CUDA numerical parity and environment remain untested.

|Provider|Plan only|Barrier|
|---|---|---|
|Kaggle|120 s, GPU ceiling USD 0, CPU staging and upload estimate USD 0.036889, staging reservation USD 1|quota unverified. CuPy alone 112886268 bytes exceeds 67108864-byte source+wheels limit. No preinstalled binary substitution|
|Modal|T4 x1, GPU 120 s, preparation up to 600 s, estimate USD 0.302963, requested reservation USD 0.40|authorization required, monthly budget setting USD 30, balance not established|
|RunPod|owner endpoint visible|custom repository adapter not ready|

No paid submission. Estimates are snapshots. Before execution revalidate expiry, commit, device, authorization and budget. Control functions, storage and transfer may add unquoted charges. Reservation is not a provider billing stop. No remote workload to clean up. Local CPU only.
