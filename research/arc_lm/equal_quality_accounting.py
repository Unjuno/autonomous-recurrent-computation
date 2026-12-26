"""Equal-quality-ish comparison accounting: step-LM w2048 20k lr5e-4 3seed vs TF d384 20k.

TF d384 has ~4.91M params and beats step-LM on bpc in this run, so step-LM needs
more than 3.16x the parameters and 3.59x the per-token MACs; speed ratios use the
recorded wall times (with GPU-contention caveat on step-LM).
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
tf = json.loads((R / "tf_d384_L2_ff1024_ctx64_20k_s0.json").read_text(encoding="utf-8-sig"))
agg = json.loads((R / "stepLM_enwik8_20m_w2048_in2_20k_lr0005_3seed_aggregate.json").read_text(encoding="utf-8-sig"))
acc = json.loads((R / "step_lm_accounting.json").read_text(encoding="utf-8"))
V = acc["vocab_enwik8_20m"]
d, layers, ff, ctx = tf["d"], tf["layers"], tf["ff"], tf["ctx"]
params_formula = (V * d + ctx * d + layers * (4 * d * d + 5 * d + 2 * d * ff + ff + 4 * d) + 2 * d + d * V + V)
# note per layer norm/bias terms checked against recorded below
per_layer = 4 * d * d + 5 * d + 2 * d * ff + ff + 4 * d
params_formula2 = V * d + ctx * d + layers * per_layer + 2 * d + d * V + V
assert params_formula2 == tf["params"], (params_formula2, tf["params"])
per_layer_mac = 3 * d * d + ctx * d + ctx * d + d * d + d * ff + ff * d
mac_tf = layers * per_layer_mac + d * V
step_mac = acc["widths"]["2048"]["mac_per_token_matmul"]
step_params = acc["widths"]["2048"]["params_total"]
step_walls = [4610.0, 5211.5, 5501.4]  # recorded walls of s0,s1,s2 (GPU shared; approximate)
tf_wall = tf["wall_seconds"]
out = {
    "tf_d384_20k": {"params": tf["params"], "mac_per_token_ctx64": mac_tf,
                     "val_bpc": tf["val_bpc"], "test_bpc": tf["test_bpc"], "wall_seconds": tf_wall},
    "step_lm_w2048_20k_lr5e-4": {"params": step_params, "mac_per_token": step_mac,
                                  "val_bpc": agg["val_bpc"]["mean"], "val_std": agg["val_bpc"]["std"],
                                  "test_bpc": agg["test_bpc"]["mean"], "test_std": agg["test_bpc"]["std"],
                                  "walls": step_walls},
    "ratios_stepLM_over_TF": {
        "params": step_params / tf["params"],
        "mac_per_token": step_mac / mac_tf,
        "val_bpc_difference_stepLM_minus_TF": agg["val_bpc"]["mean"] - tf["val_bpc"],
        "test_bpc_difference_stepLM_minus_TF": agg["test_bpc"]["mean"] - tf["test_bpc"],
        "wall_ratio_minus_one_approx": (sum(step_walls) / len(step_walls)) / tf_wall,
    },
    "targets": {"params_le_0.1x": False, "mac_le_0.1x": False, "speed_ge_3x": False},
    "verdict": "Smaller TF d384 beats step-LM w2048 20k on bpc with 3.16x fewer params, 3.59x fewer MAC/token, and 6.8-8.1x shorter wall time (contention caveat); step-LM final targets are not met in any direction.",
}
s40 = json.loads((R / "stepLM_enwik8_20m_w2048_in2_40k_lr0005_s0.json").read_text(encoding="utf-8-sig"))
out["step_lm_w2048_40k_lr5e-4"] = {
    "params": s40["params"], "mac_per_token": step_mac,
    "val_bpc": s40["val_bpc"], "test_bpc": s40["test_bpc"], "wall_seconds": s40["wall_seconds"],
    "ratios_vs_tf_d384_20k": {
        "params": s40["params"] / tf["params"], "mac_per_token": step_mac / mac_tf,
        "val_bpc_difference": s40["val_bpc"] - tf["val_bpc"],
        "test_bpc_difference": s40["test_bpc"] - tf["test_bpc"],
        "wall_ratio": s40["wall_seconds"] / tf_wall,
    },
}
(R / "equal_quality_d384_vs_steplm.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
