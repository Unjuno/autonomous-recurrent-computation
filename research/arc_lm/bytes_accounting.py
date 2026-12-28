"""Byte-level (vocab 256) step-LM vs Transformer accounting and matched-step comparison.

Uses the recorded results in results/ and formula checks against their params fields.
Single seed per arm at 5k steps; equal-quality final targets are still evaluated as
failing/not achieved (we record ratios, not a frontier claim).
"""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
V = 256
CTX = 64
D, HEADS, LAYERS, FF = 384, 6, 2, 1024


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8-sig"))


def step_params(w):
    emb = V * w
    W = w * w
    c = w * 8
    head = w * V + V
    total = emb + W + c + head
    mac = 2 * w * w + w * V
    return {"vocab": V, "width": w, "params_emb": emb, "params_W": W, "params_c": c,
            "params_head": head, "params": total, "mac_per_token_matmul": mac,
            "state_floats": w, "kv_cache": "none (single carried state h)"}


def tf_params_mac():
    tok = V * D
    pos = CTX * D
    per_layer = 3 * D * D + 3 * D + D * D + D + FF * D + FF + D * FF + D + 2 * D + 2 * D
    final_ln = 2 * D
    head = D * V + V
    params = tok + pos + LAYERS * per_layer + final_ln + head
    per_layer_mac = 3 * D * D + CTX * D + CTX * D + D * D + D * FF + FF * D
    mac = LAYERS * per_layer_mac + D * V
    kv_per_token = 2 * LAYERS * D
    return {"vocab": V, "d": D, "heads": HEADS, "layers": LAYERS, "ff": FF, "ctx": CTX,
            "params": params, "mac_per_token_at_ctx64": mac,
            "kv_floats_per_token": kv_per_token, "kv_floats_at_ctx64": kv_per_token * CTX}


tf = tf_params_mac()
tf5 = load("tf_bytes_d384_L2_ff1024_ctx64_5k_s0.json")
tf20 = load("tf_bytes_d384_L2_ff1024_ctx64_20k_s0.json")
s5_2048 = load("stepLM_bytes_20m_w2048_in2_5k_lr0005_s0.json")
s5_1024 = load("stepLM_bytes_20m_w1024_in2_5k_lr0005_s0.json")
assert tf["params"] == tf5["params"] == tf20["params"]
assert step_params(2048)["params"] == s5_2048["params"]
assert step_params(1024)["params"] == s5_1024["params"]

s20_1024 = load("stepLM_bytes_20m_w1024_in2_20k_lr0005_s0.json")
s20_2048 = load("stepLM_bytes_20m_w2048_in2_20k_lr0005_s0.json")
cos20_1024 = load("stepLM_bytes_cos_20m_w1024_in2_20k_lr0005_s0.json")
cos20_2048 = load("stepLM_bytes_cos_20m_w2048_in2_20k_lr0005_s0.json")
cosagg1024 = load("stepLM_bytes_cos_20m_w1024_in2_20k_lr0005_3seed_aggregate.json")
cos40_2048 = load("stepLM_bytes_cos_20m_w2048_in2_40k_lr0005_s0.json")
cos40_1024 = load("stepLM_bytes_cos_20m_w1024_in2_40k_lr0005_s0.json")
distill512 = load("stepLM_bytes_distill_t2048_s512_20k_s0.json")
distill320 = load("stepLM_bytes_distill_t2048_s320_20k_s0.json")
cosagg2048 = load("stepLM_bytes_cos_20m_w2048_in2_20k_lr0005_3seed_aggregate.json")
assert step_params(1024)["params"] == s20_1024["params"] == cos20_1024["params"] == cosagg1024["params"]
assert step_params(2048)["params"] == s20_2048["params"] == cos20_2048["params"]
narrow5 = {w: load(f"stepLM_bytes_20m_w{w}_in2_5k_lr0005_s0.json") for w in (256, 320, 512)}
for w in narrow5:
    assert step_params(w)["params"] == narrow5[w]["params"]
narrow_cos = {w: load(f"stepLM_bytes_cos_20m_w{w}_in2_20k_lr0005_s0.json") for w in (320, 512)}
for w in narrow_cos:
    assert step_params(w)["params"] == narrow_cos[w]["params"]
narrow_cos40 = {w: load(f"stepLM_bytes_cos_20m_w{w}_in2_40k_lr0005_s0.json") for w in (320, 512)}
for w in narrow_cos40:
    assert step_params(w)["params"] == narrow_cos40[w]["params"]
in1_2048 = load("stepLM_bytes_cos_20m_w1024_in1_20k_lr0005_s0.json")
assert in1_2048["params"] == step_params(1024)["params"]
out = {
    "study": "bytes_accounting",
    "vocab": V,
    "tf_bytes_d384_L2_ff1024_ctx64": tf,
    "step_lm_bytes": {"w1024": step_params(1024), "w2048": step_params(2048)},
    "recorded_5k_matched_steps": {
        "tf_bytes_5k": {"val_bpc": tf5["val_bpc"], "test_bpc": tf5["test_bpc"],
                        "wall_seconds": tf5["wall_seconds"], "steps": tf5["steps"]},
        "step_lm_w2048_5k": {"val_bpc": s5_2048["val_bpc"], "test_bpc": s5_2048["test_bpc"],
                             "wall_seconds": s5_2048["wall_seconds"], "steps": s5_2048["steps"]},
        "step_lm_w1024_5k": {"val_bpc": s5_1024["val_bpc"], "test_bpc": s5_1024["test_bpc"],
                             "wall_seconds": s5_1024["wall_seconds"], "steps": s5_1024["steps"]},
    },
    "ratios_stepLM_over_TF_bytes_5k": {
        "w2048": {
            "params": s5_2048["params"] / tf["params"],
            "mac_per_token": step_params(2048)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": s5_2048["val_bpc"] - tf5["val_bpc"],
            "test_bpc_difference": s5_2048["test_bpc"] - tf5["test_bpc"],
            "wall_ratio": s5_2048["wall_seconds"] / tf5["wall_seconds"],
        },
        "w1024": {
            "params": s5_1024["params"] / tf["params"],
            "mac_per_token": step_params(1024)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": s5_1024["val_bpc"] - tf5["val_bpc"],
            "test_bpc_difference": s5_1024["test_bpc"] - tf5["test_bpc"],
            "wall_ratio": s5_1024["wall_seconds"] / tf5["wall_seconds"],
        },
    },
    "tf_bytes_20k": {"val_bpc": tf20["val_bpc"], "test_bpc": tf20["test_bpc"],
                     "wall_seconds": tf20["wall_seconds"], "steps": tf20["steps"]},
    "step_lm_bytes_20k": {
        "w1024": {"val_bpc": s20_1024["val_bpc"], "test_bpc": s20_1024["test_bpc"],
                  "wall_seconds": s20_1024["wall_seconds"], "steps": s20_1024["steps"],
                  "params": s20_1024["params"], "mac_per_token": step_params(1024)["mac_per_token_matmul"]},
        "w2048": {"val_bpc": s20_2048["val_bpc"], "test_bpc": s20_2048["test_bpc"],
                  "wall_seconds": s20_2048["wall_seconds"], "steps": s20_2048["steps"],
                  "params": s20_2048["params"], "mac_per_token": step_params(2048)["mac_per_token_matmul"]},
    },
    "ratios_stepLM_over_TF_bytes_20k": {
        "w1024": {
            "params": s20_1024["params"] / tf["params"],
            "mac_per_token": step_params(1024)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": s20_1024["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": s20_1024["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": s20_1024["wall_seconds"] / tf20["wall_seconds"],
        },
        "w2048": {
            "params": s20_2048["params"] / tf["params"],
            "mac_per_token": step_params(2048)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": s20_2048["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": s20_2048["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": s20_2048["wall_seconds"] / tf20["wall_seconds"],
        },
    },
    "step_lm_bytes_cosine_20k": {
        "w1024": {"val_bpc": cos20_1024["val_bpc"], "test_bpc": cos20_1024["test_bpc"],
                  "wall_seconds": cos20_1024["wall_seconds"], "steps": cos20_1024["steps"],
                  "params": cos20_1024["params"], "mac_per_token": step_params(1024)["mac_per_token_matmul"],
                  "schedule": "cosine", "lr": cos20_1024["lr"], "lr_min": cos20_1024["lr_min"]},
        "w2048": {"val_bpc": cos20_2048["val_bpc"], "test_bpc": cos20_2048["test_bpc"],
                  "wall_seconds": cos20_2048["wall_seconds"], "steps": cos20_2048["steps"],
                  "params": cos20_2048["params"], "mac_per_token": step_params(2048)["mac_per_token_matmul"],
                  "schedule": "cosine", "lr": cos20_2048["lr"], "lr_min": cos20_2048["lr_min"]},
    },
    "step_lm_bytes_cosine_20k_3seed": {
        "w1024": {"val_bpc_mean": cosagg1024["val_bpc"]["mean"], "val_bpc_std": cosagg1024["val_bpc"]["std"],
                  "test_bpc_mean": cosagg1024["test_bpc"]["mean"], "test_bpc_std": cosagg1024["test_bpc"]["std"],
                  "wall_seconds_mean": cosagg1024["wall_seconds"]["mean"],
                  "params": cosagg1024["params"], "mac_per_token": step_params(1024)["mac_per_token_matmul"],
                  "seeds": cosagg1024["seeds"]},
        "w2048": {"val_bpc_mean": cosagg2048["val_bpc"]["mean"], "val_bpc_std": cosagg2048["val_bpc"]["std"],
                  "test_bpc_mean": cosagg2048["test_bpc"]["mean"], "test_bpc_std": cosagg2048["test_bpc"]["std"],
                  "wall_seconds_mean": cosagg2048["wall_seconds"]["mean"],
                  "params": cosagg2048["params"], "mac_per_token": step_params(2048)["mac_per_token_matmul"],
                  "seeds": cosagg2048["seeds"]},
    },
    "ratios_stepLM_over_TF_bytes_cosine_20k": {
        "w1024": {
            "params": cos20_1024["params"] / tf["params"],
            "mac_per_token": step_params(1024)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": cos20_1024["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": cos20_1024["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": cos20_1024["wall_seconds"] / tf20["wall_seconds"],
        },
        "w2048": {
            "params": cos20_2048["params"] / tf["params"],
            "mac_per_token": step_params(2048)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": cos20_2048["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": cos20_2048["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": cos20_2048["wall_seconds"] / tf20["wall_seconds"],
        },
    },
    "step_lm_bytes_cosine_40k": {
        "w1024": {"val_bpc": cos40_1024["val_bpc"], "test_bpc": cos40_1024["test_bpc"],
                  "wall_seconds": cos40_1024["wall_seconds"], "steps": cos40_1024["steps"],
                  "params": cos40_1024["params"], "mac_per_token": step_params(1024)["mac_per_token_matmul"],
                  "schedule": "cosine", "lr": cos40_1024["lr"], "lr_min": cos40_1024["lr_min"]},
        "w2048": {"val_bpc": cos40_2048["val_bpc"], "test_bpc": cos40_2048["test_bpc"],
                  "wall_seconds": cos40_2048["wall_seconds"], "steps": cos40_2048["steps"],
                  "params": cos40_2048["params"], "mac_per_token": step_params(2048)["mac_per_token_matmul"],
                  "schedule": "cosine", "lr": cos40_2048["lr"], "lr_min": cos40_2048["lr_min"]},
    },
    "ratios_stepLM_over_TF_bytes_cosine_40k": {
        "w1024": {
            "params": cos40_1024["params"] / tf["params"],
            "mac_per_token": step_params(1024)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": cos40_1024["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": cos40_1024["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": cos40_1024["wall_seconds"] / tf20["wall_seconds"],
        },
        "w2048": {
            "params": cos40_2048["params"] / tf["params"],
            "mac_per_token": step_params(2048)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": cos40_2048["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": cos40_2048["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": cos40_2048["wall_seconds"] / tf20["wall_seconds"],
        },
    },
    "step_lm_bytes_cosine_40k": {
    },
    "ratios_stepLM_over_TF_bytes_cosine_40k": {
        "w2048": {
            "params": cos40_2048["params"] / tf["params"],
            "mac_per_token": step_params(2048)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": cos40_2048["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": cos40_2048["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": cos40_2048["wall_seconds"] / tf20["wall_seconds"],
        },
    },
    "distillation_20k": {
        "w512": {"val_bpc": distill512["val_bpc"], "test_bpc": distill512["test_bpc"],
                 "wall_seconds": distill512["wall_seconds"], "steps": distill512["steps"],
                 "params": distill512["params"], "mac_per_token": step_params(512)["mac_per_token_matmul"],
                 "temperature": distill512["temperature"], "alpha": distill512["alpha"],
                 "teacher": "w2048 40k cosine (1.9923/1.8291)", "schedule": "cosine"},
        "w320": {"val_bpc": distill320["val_bpc"], "test_bpc": distill320["test_bpc"],
                 "wall_seconds": distill320["wall_seconds"], "steps": distill320["steps"],
                 "params": distill320["params"], "mac_per_token": step_params(320)["mac_per_token_matmul"],
                 "temperature": distill320["temperature"], "alpha": distill320["alpha"],
                 "teacher": "w2048 40k cosine (1.9923/1.8291)", "schedule": "cosine"},
    },
    "narrow_widths_5k": {
        str(w): {
            "val_bpc": narrow5[w]["val_bpc"], "test_bpc": narrow5[w]["test_bpc"],
            "wall_seconds": narrow5[w]["wall_seconds"], "params": narrow5[w]["params"],
            "mac_per_token": step_params(w)["mac_per_token_matmul"],
            "ratios_vs_tf_bytes_5k": {
                "params": narrow5[w]["params"] / tf["params"],
                "mac_per_token": step_params(w)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
                "val_bpc_difference": narrow5[w]["val_bpc"] - tf5["val_bpc"],
                "test_bpc_difference": narrow5[w]["test_bpc"] - tf5["test_bpc"],
                "wall_ratio": narrow5[w]["wall_seconds"] / tf5["wall_seconds"],
            },
            "val_bpc_difference_vs_tf_bytes_20k": narrow5[w]["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference_vs_tf_bytes_20k": narrow5[w]["test_bpc"] - tf20["test_bpc"],
        } for w in (256, 320, 512)
    },
    "narrow_widths_cosine_40k": {
        str(w): {
            "val_bpc": narrow_cos40[w]["val_bpc"], "test_bpc": narrow_cos40[w]["test_bpc"],
            "wall_seconds": narrow_cos40[w]["wall_seconds"], "params": narrow_cos40[w]["params"],
            "mac_per_token": step_params(w)["mac_per_token_matmul"],
            "val_bpc_difference_vs_tf_bytes_20k": narrow_cos40[w]["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference_vs_tf_bytes_20k": narrow_cos40[w]["test_bpc"] - tf20["test_bpc"],
            "wall_ratio_vs_tf_bytes_20k": narrow_cos40[w]["wall_seconds"] / tf20["wall_seconds"],
        } for w in (320, 512)
    },
    "narrow_widths_cosine_20k": {
        str(w): {
            "val_bpc": narrow_cos[w]["val_bpc"], "test_bpc": narrow_cos[w]["test_bpc"],
            "wall_seconds": narrow_cos[w]["wall_seconds"], "params": narrow_cos[w]["params"],
            "mac_per_token": step_params(w)["mac_per_token_matmul"],
            "ratios_vs_tf_bytes_5k": {
                "params": narrow_cos[w]["params"] / tf["params"],
                "mac_per_token": step_params(w)["mac_per_token_matmul"] / tf["mac_per_token_at_ctx64"],
                "val_bpc_difference": narrow_cos[w]["val_bpc"] - tf5["val_bpc"],
                "test_bpc_difference": narrow_cos[w]["test_bpc"] - tf5["test_bpc"],
                "wall_ratio": narrow_cos[w]["wall_seconds"] / tf5["wall_seconds"],
            },
            "val_bpc_difference_vs_tf_bytes_20k": narrow_cos[w]["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference_vs_tf_bytes_20k": narrow_cos[w]["test_bpc"] - tf20["test_bpc"],
        } for w in (320, 512)
    },
    "step_lm_bytes_inner1_cosine_20k": {
        "w1024": {"val_bpc": in1_2048["val_bpc"], "test_bpc": in1_2048["test_bpc"],
                  "wall_seconds": in1_2048["wall_seconds"], "steps": in1_2048["steps"],
                  "params": in1_2048["params"],
                  "mac_per_token": step_params(1024)["mac_per_token_matmul"] // 2,
                  "inner_steps": 1, "schedule": "cosine"},
    },
    "ratios_stepLM_over_TF_bytes_inner1_cosine_20k": {
        "w1024": {
            "params": in1_2048["params"] / tf["params"],
            "mac_per_token": (step_params(1024)["mac_per_token_matmul"] // 2) / tf["mac_per_token_at_ctx64"],
            "val_bpc_difference": in1_2048["val_bpc"] - tf20["val_bpc"],
            "test_bpc_difference": in1_2048["test_bpc"] - tf20["test_bpc"],
            "wall_ratio": in1_2048["wall_seconds"] / tf20["wall_seconds"],
        },
    },
    "targets": {"params_le_0.1x": False, "mac_le_0.1x": False, "speed_ge_3x": False},
    "verdict": ("At matched 5k steps, byte-level step-LM beats the byte-level TF d384 on bpc at w1024/w2048, "
                "but at narrow widths w320/w512 (which approach or meet the <=0.1x accounting targets) step-LM "
                "is WORSE than TF bytes 5k: w320 +0.1761/+0.1779 bpc with 0.090x params/0.097x MAC and 11.2x wall; "
                "w512 +0.0314/+0.0262 bpc with 0.177x params/0.222x MAC and 11.3x wall. At matched 20k steps, TF "
                "bytes reaches 2.1419/1.9978 in 535.7s; constant-lr step-LM reaches 2.2051/2.0704 "
                "(+0.0631/+0.0727, w1024) and 2.1762/2.0376 (+0.0343/+0.0398, w2048). A cosine lr schedule "
                "(5e-4 -> 5e-5) substantially improves both to w1024 2.0888/1.9343 and w2048 2.0105/1.8601, beating "
                "TF bytes 20k by -0.0531/-0.0635 (w1024, 0.530x params/0.800x MAC/9.99x wall) and -0.1314/-0.1377 "
                "(w2048, 1.763x/3.022x/10.16x wall). A 3-seed confirmation (seeds 0-2) for w1024 cosine 20k gives "
                "val 2.0913 +/- 0.0026 / test 1.9334 +/- 0.0021 (mean wall 4492.3s), still beating TF bytes 20k by "
                "-0.0506/-0.0644. A 3-seed confirmation (seeds 0-2) for w2048 cosine 20k gives val 2.0144 +/- 0.0036 / "
                "test 1.8562 +/- 0.0034 (mean wall 4905.8s), still beating TF bytes 20k by -0.1275/-0.1416. "
                "At 40k cosine steps, w2048 reaches 1.9923/1.8291 (20k 2.0105/1.8601 -> -0.0182/-0.0310), beating "
                "TF bytes 20k by -0.1496/-0.1687 at 1.763x params/3.022x MAC/18.88x wall. Reducing inner steps from 2 "
                "to 1 at w1024 cosine 20k gives 2.1047/1.9454 bpb (+0.0159/+0.0111 worse than inner=2) but halves "
                "MAC to 0.400x and wall to 2106.9s (3.93x slower than TF bytes 20k). Cosine schedule on narrow "
                "target-compliant widths: w320 2.3971/2.2679 bpb (+0.0173/+0.0086 vs TF bytes 5k; +0.2551/+0.2701 vs "
                "TF bytes 20k) and w512 2.2372/2.0951 (+0.0953/+0.0973 vs TF bytes 20k). Distillation (soft KD, "
                "T=2.0, alpha=0.5, 20k steps): w512 2.2966/2.1546 (WORSE than direct cosine 20k 2.2372/2.0951 by "
                "+0.0594/+0.0595), w320 2.4857/2.3344 (WORSE than direct cosine 20k 2.3971/2.2679 by "
                "+0.0886/+0.0665). Distillation did NOT transfer knowledge effectively. Final targets "
                "(params<=0.1x, MAC<=0.1x, speed>=3x) remain unachieved."),

    "limits": ("One seed per arm; derived byte-level models; params/MAC formula accounting; wall times "
               "may include GPU contention when runs overlap."),
}
(R / "bytes_accounting.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
