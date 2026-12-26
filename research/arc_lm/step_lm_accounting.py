"""Parameter / per-token MAC / persistent-state accounting for the derived step-loop LM.

Reads the local 20MB enwik8 vocabulary and checks the parameter formula against
the recorded `params` fields in results; computes the same formula for widths
where no run exists yet. This is accounting only (not equal-quality evidence).
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
text = (HERE / "data" / "enwik8_20m.txt").read_text(encoding="utf-8")
vocab = len(set(text))
print("enwik8_20m vocab:", vocab)
inner = 2
out = {"vocab_enwik8_20m": vocab, "inner_steps": inner, "widths": {}}
for w in (512, 1024, 2048, 4096):
    emb = vocab * w
    W = w * w
    c = w * 8
    head = w * vocab + vocab
    total = emb + W + c + head
    mac = inner * w * w + w * vocab          # matmul MACs per token (batch 1)
    elem = inner * w * 2                     # gelu + feedback add (elementwise ops)
    out["widths"][str(w)] = {
        "params_emb": emb, "params_W": W, "params_c": c, "params_head": head,
        "params_total": total,
        "mac_per_token_matmul": mac,
        "elementwise_ops_per_token": elem,
        "state_floats": w,
        "state_bytes_fp32": 4 * w,
        "state_bytes_fp64": 8 * w,
        "kv_cache": "none (single carried state h)",
    }
# check against recorded params
checks = []
for tag, w, expect in (
    ("stepLM_enwik8_20m_w1024_in2_5k_lr0005_s0", 1024, 6720204),
    ("stepLM_enwik8_20m_w2048_in2_5k_lr0005_s0", 2048, 15534796),
):
    j = json.loads((RESULTS / f"{tag}.json").read_text(encoding="utf-8-sig"))
    formula = out["widths"][str(w)]["params_total"]
    ok = formula == j["params"] == expect
    checks.append({"tag": tag, "recorded_params": j["params"], "formula_params": formula, "expected": expect, "pass": ok})
    print("PARAM CHECK", tag, j["params"], formula, "PASS" if ok else "FAIL")
out["params_checks"] = checks
assert all(c["pass"] for c in checks)
# compare KV-cache-free state memory with a Transformer KV example from H13 formula
# M_KV = 2*L*S*D*b bytes; use L=2, D=64, S=64/128/256, b=2 bytes as an illustrative scale only.
out["illustrative_transformer_kv_bytes"] = {str(S): 2 * 2 * S * 64 * 2 for S in (64, 128, 256)}
out["limits"] = ("Accounting only. Derived step-loop LM with learnable embedding/head; not Original ARC. "
                 "MAC excludes elementwise ops/normalization/softmax and embedding lookup. "
                 "No equal-quality Transformer comparison is claimed.")
(RESULTS / "step_lm_accounting.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
