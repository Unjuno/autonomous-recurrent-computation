"""Zero-learning parameter/MAC/KV accounting: step-loop LM w2048 vs parameter-matched Transformer.

Derived models both; not Original ARC. Checks the PT config d=768, heads=8, layers=2,
ff=2048, ctx=64 (15,326,924 params; formula matched torch instantiation earlier)
against step-loop LM w2048 (15,534,796 params, 14,049,280 matmul MAC/token).
Shows the gap to the stated final targets (params <=1/10, MAC <=1/10) is not met
by the current parameter-matched comparison.
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
acc = json.loads((RES / "step_lm_accounting.json").read_text(encoding="utf-8"))
V = acc["vocab_enwik8_20m"]
d, heads, layers, ff, ctx = 768, 8, 2, 2048, 64
tok = V * d
pos = ctx * d
per_layer = (3 * d * d + 3 * d + d * d + d + ff * d + ff + d * ff + d + 2 * d + 2 * d)
final_ln = 2 * d
head = d * V + V
tf_params = tok + pos + layers * per_layer + final_ln + head
assert tf_params == 15326924, tf_params
# per-token inference matmul MACs at context length ctx
per_layer_mac = 3 * d * d + ctx * d + ctx * d + d * d + d * ff + ff * d
tf_mac = layers * per_layer_mac + d * V
# KV cache floats/token = 2 (K,V) * layers * d ; total at ctx
kv_floats_per_token = 2 * layers * d
kv_floats_ctx = kv_floats_per_token * ctx
step = acc["widths"]["2048"]
out = {
 "step_lm_w2048": {"params": step["params_total"], "mac_per_token": step["mac_per_token_matmul"],
                   "state_floats": step["state_floats"], "kv_cache_floats": 0},
 "transformer_d768_L2_ff2048_ctx64": {
     "vocab": V, "d": d, "heads": heads, "layers": layers, "ff": ff, "ctx": ctx,
     "params": tf_params, "mac_per_token_at_ctx64": tf_mac,
     "kv_floats_per_token": kv_floats_per_token, "kv_floats_at_ctx64": kv_floats_ctx,
     "params_formula_parts": {"tok": tok, "pos": pos, "layers_total": layers * per_layer,
                               "final_ln": final_ln, "head": head},
 },
 "ratios_stepLM_over_TF": {
     "params": step["params_total"] / tf_params,
     "mac_per_token": step["mac_per_token_matmul"] / tf_mac,
     "persistent_state_floats_at_ctx64": step["state_floats"] / kv_floats_ctx,
 },
 "targets": {"params_le_0.1_TF": False, "mac_le_0.1_TF": False,
             "note": "Accounting only; current parameter-matched comparison is ~1x, not 0.1x; no speed or equal-quality claim."},
}
(RES / "inference_accounting.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
