"""H13 memory accounting v1: zero-learning arithmetic verification.

Checks the documented Transformer KV-cache and ARC persistent-state formulas
for batch size 1 and fixed model dimensions:

    M_KV  = 2 * L * S * D_KV * b   bytes
    M_ARC = N * b                 bytes

No model, training or inference is run.  Only exact integer arithmetic and
the stated O(S) vs O(1) scaling statement are evaluated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent.parent
OUT_DIR = ROOT / "experiments" / "h13_memory_accounting_v1"

KIB = 1024
GIB = 1024 ** 3
L_MAIN = 32
S_MAIN = 32768
D_KV_MAIN = 1024
N_MAIN = 4096
BYTES_MAIN = 2  # FP16/BF16
S_GRID = [1024, 4096, 32768, 131072]


def text_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def m_kv_bytes(layers: int, context: int, d_kv: int, b: int) -> int:
    return 2 * layers * context * d_kv * b


def m_arc_bytes(width: int, b: int) -> int:
    return width * b


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    kv = m_kv_bytes(L_MAIN, S_MAIN, D_KV_MAIN, BYTES_MAIN)
    arc = m_arc_bytes(N_MAIN, BYTES_MAIN)
    kv_gib = kv / GIB
    arc_kib = arc / KIB
    ratio = kv / arc

    scaling = []
    for s in S_GRID:
        kv_s = m_kv_bytes(L_MAIN, s, D_KV_MAIN, BYTES_MAIN)
        arc_s = m_arc_bytes(N_MAIN, BYTES_MAIN)
        scaling.append({
            "context_tokens": s,
            "kv_bytes": kv_s,
            "kv_gib": kv_s / GIB,
            "arc_bytes": arc_s,
            "arc_kib": arc_s / KIB,
            "kv_to_arc_ratio": kv_s / arc_s,
        })

    # Scaling properties: KV linear in S; ARC constant in S.
    kv_linear = all(
        scaling[i + 1]["kv_bytes"] * scaling[i]["context_tokens"]
        == scaling[i]["kv_bytes"] * scaling[i + 1]["context_tokens"]
        for i in range(len(scaling) - 1)
    )
    arc_constant = len({row["arc_bytes"] for row in scaling}) == 1

    # Independent small reference using numpy integers (exact for these ranges).
    kv_np = int(np.int64(2) * np.int64(L_MAIN) * np.int64(S_MAIN)
                * np.int64(D_KV_MAIN) * np.int64(BYTES_MAIN))
    arc_np = int(np.int64(N_MAIN) * np.int64(BYTES_MAIN))

    main_ok = (
        kv == 4_294_967_296
        and arc == 8192
        and kv_gib == 4.0
        and arc_kib == 8.0
        and ratio == 524288.0
        and kv_np == kv and arc_np == arc
    )
    scaling_ok = bool(kv_linear and arc_constant)
    verdict = (
        "H13_MEMORY_ACCOUNTING_EXACT; CONDITIONAL_OS_VS_O1_VERIFIED"
        if (main_ok and scaling_ok) else
        "FAIL: main_ok=%s scaling_ok=%s" % (main_ok, scaling_ok)
    )

    result = {
        "study": "ARC-AOS",
        "version": "h13_memory_accounting_v1",
        "kind": "zero_new_learning_analytic_numerical_verification",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_claims": {
            "document": "ARC structural advantage and reward design (re-shared 2026-12-16)",
            "formula_kv": "M_KV = 2 * L * S * D_KV * b",
            "formula_arc": "M_ARC = N * b",
            "claimed_complexity": "Transformer O(S), ARC O(1) for fixed width/layers",
            "exclusions": ["model weights", "temporary buffers", "vocab output", "extra memory mechanisms"],
            "equal_quality_assumed": False,
        },
        "assumptions": {
            "batch_size": 1,
            "arc_holds_single_state_vector": True,
            "same_numeric_precision": True,
            "unit_conventions": "1 KiB = 2^10 bytes; 1 GiB = 2^30 bytes",
        },
        "parameters": {
            "L": L_MAIN, "S": S_MAIN, "D_KV": D_KV_MAIN, "N": N_MAIN, "b_bytes": BYTES_MAIN,
        },
        "main": {
            "kv_bytes": kv,
            "kv_gib": kv_gib,
            "arc_bytes": arc,
            "arc_kib": arc_kib,
            "kv_to_arc_ratio": ratio,
            "claimed_kv_gib": 4.0,
            "claimed_arc_kib": 8.0,
            "match": main_ok,
        },
        "scaling": {
            "context_tokens": S_GRID,
            "rows": scaling,
            "kv_linear_in_S": bool(kv_linear),
            "arc_constant_in_S": bool(arc_constant),
        },
        "verdict": verdict,
        "pass": bool(main_ok and scaling_ok),
        "new_learning_attempts": 0,
        "limits": ("Arithmetic/unit and conditional O(S) vs O(1) persistent-state "
                   "statement only. Does not verify equal quality, long-context "
                   "retrieval, language modeling, inference time/MACs, or "
                   "information-theoretic limits of fixed-capacity state."),
    }

    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (out / "scaling.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["context_tokens", "kv_bytes", "kv_gib", "arc_bytes", "arc_kib",
                         "kv_to_arc_ratio"])
        for row in scaling:
            writer.writerow([
                row["context_tokens"], row["kv_bytes"], f"{row['kv_gib']:.17g}",
                row["arc_bytes"], f"{row['arc_kib']:.17g}",
                f"{row['kv_to_arc_ratio']:.17g}",
            ])

    print(json.dumps({
        "verdict": verdict,
        "kv_bytes": kv,
        "kv_gib": kv_gib,
        "arc_bytes": arc,
        "arc_kib": arc_kib,
        "kv_to_arc_ratio": ratio,
        "kv_linear_in_S": bool(kv_linear),
        "arc_constant_in_S": bool(arc_constant),
    }, indent=2), flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
