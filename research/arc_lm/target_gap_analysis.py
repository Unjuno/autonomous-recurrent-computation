"""Exact parameter/MAC/speed gap from byte-level step-LM to final targets.

Computes which step-LM widths would satisfy params<=0.1x and MAC<=0.1x relative to
byte-level TF d384 (recorded params 2,983,680; MAC 2,949,120) and char-level TF
d384/d768 references, plus speed factors from recorded CPU latency benchmarks.
Accounting only: quality at those tiny widths is untested and expected to fail.
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
V = 256
CTX = 64


def step_params(w):
    return V * w + w * w + 8 * w + (w * V + V)


def step_mac(w):
    return 2 * w * w + w * V


tf_bytes = {"params": 2983680, "mac_per_token": 2949120, "context": CTX,
            "kv_floats_at_ctx": 2 * 2 * 384 * CTX}
tf_char384 = {"params": 4912332, "mac_per_token": 3912192}
tf_char768 = {"params": 15326924, "mac_per_token": 13329408}


def max_width(fn, limit):
    w = 1
    while fn(w + 1) <= limit:
        w += 1
    return w


targets = {}
for name, ref in (("tf_bytes_d384", tf_bytes), ("tf_char_d384", tf_char384), ("tf_char_d768", tf_char768)):
    pmax = max_width(step_params, 0.1 * ref["params"])
    mmax = max_width(step_mac, 0.1 * ref["mac_per_token"])
    targets[name] = {"ref_params": ref["params"], "ref_mac": ref["mac_per_token"],
                     "params_10pct_limit": 0.1 * ref["params"],
                     "mac_10pct_limit": 0.1 * ref["mac_per_token"],
                     "max_width_params_le_10pct": pmax,
                     "max_width_mac_le_10pct": mmax,
                     "joint_max_width_both_le_10pct": min(pmax, mmax)}
widths = {}
for w in (256, 320, 325, 344, 512, 1024, 2048):
    widths[str(w)] = {"params": step_params(w), "mac_per_token": step_mac(w),
                      "params_ratio_vs_tf_bytes": step_params(w) / tf_bytes["params"],
                      "mac_ratio_vs_tf_bytes": step_mac(w) / tf_bytes["mac_per_token"],
                      "meets_params_10pct_vs_tf_bytes": step_params(w) <= 0.1 * tf_bytes["params"],
                      "meets_mac_10pct_vs_tf_bytes": step_mac(w) <= 0.1 * tf_bytes["mac_per_token"]}
speed = json.loads((R / "inference_speed_bench_bytes.json").read_text(encoding="utf-8"))
speed_gap = {
    "tf_over_stepLM_w1024": speed["speed_ratio_stepLM_w1024_over_TF"],
    "tf_over_stepLM_w2048": speed["speed_ratio_stepLM_w2048_over_TF"],
    "required_speedup_for_3x_faster_w1024": 3.0 * speed["speed_ratio_stepLM_w1024_over_TF"],
    "required_speedup_for_3x_faster_w2048": 3.0 * speed["speed_ratio_stepLM_w2048_over_TF"],
    "note": "CPU random-weight batch1 seq64 measurements; not equal-quality trained inference.",
}
out = {"study": "target_gap_analysis", "vocab": V,
       "step_lm_formulas": {"params": "2*256*w + w^2 + 8*w (emb+W+c+head)", "mac_per_token": "2*w^2 + 256*w"},
       "targets": targets, "widths": widths, "speed_gap": speed_gap,
       "quality_evidence": {"bytes_w1024_5k": "val 2.3029/test 2.1704 bpb", "bytes_w2048_5k": "val 2.2521/test 2.1168 bpb",
                            "tf_bytes_d384_5k": "val 2.3798/test 2.2593 bpb",
                            "bytes_w320_5k": "val 2.5559/test 2.4372 bpb (params/MAC meet <=0.1x accounting targets but worse than TF bytes 5k by +0.176/+0.178)",
                            "bytes_w512_5k": "val 2.4112/test 2.2854 bpb (worse than TF bytes 5k by +0.031/+0.026)",
                            "tf_bytes_d384_20k": "val 2.1419/test 1.9978 bpb", "note": "quality at widths <=325 tested at w320 5k only and fails badly; w256 untested"},
       "limits": "Accounting only; equal-quality and speed targets remain unmet/unverified."}
(R / "target_gap_analysis.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
