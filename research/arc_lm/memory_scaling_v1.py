"""Peak CUDA memory scaling vs sequence length: fixed-state K2 vs TF attention."""
from __future__ import annotations
import json
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
K2_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return {"peak_allocated_mb": peak / 1e6,
            "peak_delta_over_idle_mb": (peak - base) / 1e6}


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    ck = torch.load(K2_CKPT, map_location=device)
    m = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms",
                          seed=0, e_in=32).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=1024).to(device).eval()
    res = {"study": "memory_scaling_v1", "batch": 1,
           "our_params": m.params(), "our_state_floats": 315,
           "tf_params_ctx1024": tf.params(), "results": {}}
    for T in (64, 256, 512, 1024):
        tok = torch.randint(0, 256, (1, T), device=device)
        with torch.no_grad():
            our = measure(lambda: m(tok))
            tfr = measure(lambda: tf(tok))
        res["results"][str(T)] = {"our_k2": our, "tf_d384_ctx1024": tfr}
        print(T, "ours", round(our["peak_allocated_mb"], 2), "MB",
              "TF", round(tfr["peak_allocated_mb"], 2), "MB", flush=True)
    res["limits"] = ("Peak allocated CUDA memory during one batch1 full forward (no KV cache), "
                     "trained K2 10k checkpoint vs random TFTeacher d384 ctx1024; derived, NOT Original ARC.")
    (RESULTS / "memory_scaling_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
