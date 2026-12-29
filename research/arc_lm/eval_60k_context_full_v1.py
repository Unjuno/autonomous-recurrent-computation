"""Full held-out evaluation of the 60k input-bottleneck model at seq=64..1024."""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt")


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    torch.manual_seed(0)
    m = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms",
                          seed=0, e_in=32).to(device)
    m.load_state_dict(torch.load(CKPT, map_location=device))
    m.eval()
    res = {"study": "eval_60k_context_full_v1", "train_steps": 60000,
           "params": m.params(), "mac_per_token": m.mac_per_token(),
           "state_floats": 266, "eval_batch": 16, "eval_batches": 16,
           "eval_seed": 1234, "results": {}}
    for seq in (64, 128, 256, 512, 1024):
        t0 = time.time()
        va = evaluate(m, data["val"], 16, seq, device, batches=16, seed=1234)
        te = evaluate(m, data["test"], 16, seq, device, batches=16, seed=1234)
        res["results"][str(seq)] = {"val_bpc": bpc(va), "test_bpc": bpc(te),
                                    "wall_seconds": time.time() - t0}
        print(seq, round(bpc(va), 4), round(bpc(te), 4), f"{time.time()-t0:.1f}s", flush=True)
    res["limits"] = ("60k checkpoint trained seq64, evaluated on held-out windows of length seq "
                     "(same batch/batches/seed across lengths); single seed; derived, NOT Original ARC.")
    (RESULTS / "eval_60k_context_full_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
