"""Spectral/nonnormality diagnostics for trained ARC W (analytical studies I/II/IV)."""
from __future__ import annotations
import glob
import json
import os
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
out = {"reference_orthogonal_n1024": {"sv_all": 1.0, "stable_rank": 1024.0,
                                      "nonnormality_departure": 0.0},
       "arc_trained": []}
for fn in sorted(glob.glob(str(HERE / "weights" / "w1024_arc_arc_N1024_s*.pt"))):
    state = torch.load(fn, map_location="cpu", weights_only=True)
    W = state["raw"].numpy().astype(np.float64)
    sv = np.linalg.svd(W, compute_uv=False)
    fro2 = float(np.sum(W * W))
    nonnorm = float(np.linalg.norm(W @ W.T - W.T @ W, "fro") / fro2) if fro2 > 0 else 0.0
    out["arc_trained"].append({
        "file": os.path.basename(fn),
        "seed": int(os.path.basename(fn).split("_s")[-1].split(".")[0]),
        "sv_max": float(sv[0]), "sv_min": float(sv[-1]),
        "stable_rank": float(fro2 / (sv[0] * sv[0])),
        "nonnormality_departure": nonnorm,
        "rank_sv_gt_0.1svmax": int(np.sum(sv > 0.1 * sv[0])),
        "rank_sv_gt_0.01svmax": int(np.sum(sv > 0.01 * sv[0])),
    })
(HERE / "spectral_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
