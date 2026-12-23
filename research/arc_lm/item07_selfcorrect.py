"""Item 07: self-correction by continued computation on a saved compliant model.

Loads checkpoints/compliant_w.npz (context-2, 10-bit checkpoint), runs the ARC
for 20 synchronous steps on the validation input, and compares the first 10
readouts (pass 1) with the next 10 (pass 2, starting from pass-1's state)
against the same next-token code. No retraining: pass 2 is pure extra compute.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS)); sys.path.insert(0, str(ROOT))
import arc_lang_compliant_v8 as V  # noqa: E402
from src.model_kernel_v1 import forward  # noqa: E402

BITS = 10


def main():
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text)); stoi = {ch: i for i, ch in enumerate(chars)}; vocab = len(chars)
    ids = np.array([stoi[ch] for ch in text], dtype=np.int64)
    n = len(ids); n_te = int(n * 0.05); n_va = int(n * 0.05)
    tr = ids[: n - n_va - n_te]; va = ids[n - n_va - n_te : n - n_te]
    freq = np.bincount(tr, minlength=vocab).astype(np.float64)
    V.N_BITS = BITS
    code = V.codes(vocab, "maxmin", freq)
    pos = np.arange(len(va) - 1)
    x = np.zeros((len(pos), vocab * 2))
    for j in range(2):
        shift = 1 - j
        tok = np.where(pos - shift >= 0, va[np.maximum(pos - shift, 0)], 0)
        x[pos, j * vocab + tok] = 1.0
    y = va[1:]
    z = np.load(ROOT / "checkpoints" / "compliant_w.npz")
    w, c = z["w"], z["c"]
    out = forward(x, w, c, 2 * BITS, "A2")
    tgt = code[y]

    def report(seg):
        bits = np.sign(seg)
        d2 = ((seg[:, None, :] - code[None, :, :]) ** 2).sum(-1)
        return {"bit_acc": float(np.mean(bits == tgt)),
                "token_acc": float(np.mean(np.argmin(d2, axis=1) == y))}

    rec = {"study": "item07_selfcorrect", "checkpoint": "checkpoints/compliant_w.npz",
           "pass1": report(out[:, :BITS]), "pass2": report(out[:, BITS:]),
           "improved_bit_acc": None,
           "limits": "Single saved checkpoint, 20 forward steps, no retraining; pass 2 starts from pass 1's state. Proxy for self-correction by continued computation only."}
    rec["improved_bit_acc"] = bool(rec["pass2"]["bit_acc"] > rec["pass1"]["bit_acc"])
    (ROOT / "results" / "item07_selfcorrect.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("pass1", "pass2", "improved_bit_acc")}, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
