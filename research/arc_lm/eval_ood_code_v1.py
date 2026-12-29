"""OOD evaluation on a local Python-code byte corpus (derived; NOT Original ARC).

Evaluates trained K2 10k and K3 60k enwik8 checkpoints on held-out enwik8 test
and on concatenated repository Python source bytes (OOD), same seq64/batch16
window protocol (batches=16, seed1234). Reports bpc and per-byte accuracy gap.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import batched, bpc
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = HERE / "results"
K2_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_k2_D315_10k.pt")
K3_CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_60k.pt")


def eval_bytes(model, ids, device, batch=16, seq=64, batches=16, seed=1234):
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    with torch.no_grad():
        for _ in range(batches):
            x, y = batched(ids, batch, seq, rng, device)
            logits = model(x)
            tot += float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), reduction="sum"))
            n += int(y.numel())
    return bpc(tot / n)


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    # local Python code corpus (sorted files under research/) as OOD byte stream
    chunks = []
    for p in sorted((ROOT / "research").rglob("*.py")):
        try:
            chunks.append(p.read_bytes())
        except Exception:
            pass
    code_bytes = b"".join(chunks)
    ood = torch.tensor(list(code_bytes[:1_000_000]), dtype=torch.long)
    res = {"study": "ood_eval_code_v1", "ood_source": "research/**/*.py bytes",
           "ood_bytes": int(len(ood)), "seq": 64, "batch": 16, "batches": 16,
           "seed": 1234, "models": {}}
    models = {}
    ck = torch.load(K2_CKPT, map_location=device)
    m2 = MultiMatrixStepLM(256, D=315, n_mats=2, inner_steps=2, norm="rms", seed=0, e_in=32).to(device)
    m2.load_state_dict(ck["state_dict"]); m2.eval(); models["K2_M2_D315_10k"] = m2
    m3 = MultiMatrixStepLM(256, D=266, n_mats=3, inner_steps=3, norm="rms", seed=0, e_in=32).to(device)
    m3.load_state_dict(torch.load(K3_CKPT, map_location=device)); m3.eval()
    models["K3_M3_D266_60k"] = m3
    for name, m in models.items():
        ind = eval_bytes(m, data["test"], device)
        ood_b = eval_bytes(m, ood, device)
        res["models"][name] = {"params": m.params(), "mac_per_token": m.mac_per_token(),
                               "enwik8_test_bpc": ind, "code_ood_bpc": ood_b,
                               "ood_gap_bpc": ood_b - ind}
        print(name, "enwik8", round(ind, 4), "code_ood", round(ood_b, 4),
              "gap", round(ood_b - ind, 4), flush=True)
    res["limits"] = ("OOD = repository Python source bytes (distribution shift from enwik8); "
                     "small fixed 1MB cap; window protocol batches16 seed1234; single seed; derived, NOT Original ARC.")
    (RESULTS / "ood_eval_code_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
