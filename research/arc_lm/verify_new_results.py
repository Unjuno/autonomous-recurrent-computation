"""Verify committed 20MB enwik8 step-loop numbers against their JSON artifacts and docs."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8-sig"))


checks = []

# w1024 seed0 learning curve
w1024 = {
    1000: "stepLM_enwik8_20m_w1024_in2_1k_s0.json",
    5000: "stepLM_enwik8_20m_w1024_in2_5k_s0.json",
    10000: "stepLM_enwik8_20m_w1024_in2_10k_s0.json",
    20000: "stepLM_enwik8_20m_w1024_in2_20k_s0.json",
}
exp1024 = {
    1000: (2.5479, 2.3892),
    5000: (2.3654, 2.1986),
    10000: (2.3295, 2.1669),
    20000: (2.3170, 2.1549),
}
for steps, fn in w1024.items():
    j = load(fn)
    v, t = round(j["val_bpc"], 4), round(j["test_bpc"], 4)
    checks.append((f"w1024 {steps} val/test", (v, t) == exp1024[steps], (v, t), exp1024[steps]))
    checks.append((f"w1024 {steps} params", j["params"] == 6720204, j["params"], 6720204))

# 3-seed 5k aggregate
agg = load("stepLM_enwik8_20m_5k_3seed_aggregate.json")
print("5k 3seed aggregate keys:", list(agg.keys()))
print(json.dumps(agg, indent=1)[:800])

# w2048 seed0 curve
w2048 = {
    5000: ("stepLM_enwik8_20m_w2048_in2_5k_s0.json", (2.3402, 2.1720)),
    20000: ("stepLM_enwik8_20m_w2048_in2_20k_s0.json", (2.2869, 2.1107)),
    40000: ("stepLM_enwik8_20m_w2048_in2_40k_s0.json", (2.2672, 2.1012)),
}
for steps, (fn, exp) in w2048.items():
    j = load(fn)
    v, t = round(j["val_bpc"], 4), round(j["test_bpc"], 4)
    checks.append((f"w2048 {steps} val/test", (v, t) == exp, (v, t), exp))
    checks.append((f"w2048 {steps} params", j["params"] == 15534796, j["params"], 15534796))

# aggregate consistency
curve = load("stepLM_enwik8_20m_w2048_in2_curve_aggregate.json")
for steps, fn in [("5000", "stepLM_enwik8_20m_w2048_in2_5k_s0.json"),
                  ("20000", "stepLM_enwik8_20m_w2048_in2_20k_s0.json"),
                  ("40000", "stepLM_enwik8_20m_w2048_in2_40k_s0.json")]:
    j = load(fn)
    c = curve["points"][steps]
    checks.append((f"curve {steps}", c["val_bpc"] == j["val_bpc"] and c["test_bpc"] == j["test_bpc"], c, (j["val_bpc"], j["test_bpc"])))

# w2048 lr 5e-4 5k 3-seed aggregate
agg5 = load("stepLM_enwik8_20m_w2048_in2_5k_lr0005_3seed_aggregate.json")
import statistics
for key in ("val_bpc", "test_bpc"):
    vals = []
    for s in range(3):
        j = load(f"stepLM_enwik8_20m_w2048_in2_5k_lr0005_s{s}.json")
        assert j["lr"] == 0.0005 and j["steps"] == 5000 and j["width"] == 2048
        vals.append(j[key])
    checks.append((f"lr5e-4 5k {key} mean", abs(agg5[key]["mean"] - statistics.mean(vals)) < 1e-12, agg5[key]["mean"], statistics.mean(vals)))
    checks.append((f"lr5e-4 5k {key} std", abs(agg5[key]["std"] - statistics.stdev(vals)) < 1e-12, agg5[key]["std"], statistics.stdev(vals)))

# w1024 5k lr5e-4 3-seed aggregate
w1024agg = load("stepLM_enwik8_20m_w1024_in2_5k_lr0005_3seed_aggregate.json")
vals_v, vals_t = [], []
for s in range(3):
    j = load(f"stepLM_enwik8_20m_w1024_in2_5k_lr0005_s{s}.json")
    assert j["lr"] == 0.0005 and j["steps"] == 5000 and j["width"] == 1024 and j["params"] == 6720204
    vals_v.append(j["val_bpc"]); vals_t.append(j["test_bpc"])
for key, vals in (("val_bpc", vals_v), ("test_bpc", vals_t)):
    checks.append((f"w1024 lr5e-4 5k {key} mean", abs(w1024agg[key]["mean"] - statistics.mean(vals)) < 1e-12, w1024agg[key]["mean"], statistics.mean(vals)))
    checks.append((f"w1024 lr5e-4 5k {key} std", abs(w1024agg[key]["std"] - statistics.stdev(vals)) < 1e-12, w1024agg[key]["std"], statistics.stdev(vals)))

# w2048 20k lr5e-4 3-seed aggregate
w2048agg = load("stepLM_enwik8_20m_w2048_in2_20k_lr0005_3seed_aggregate.json")
vals_v, vals_t = [], []
for s in range(3):
    j = load(f"stepLM_enwik8_20m_w2048_in2_20k_lr0005_s{s}.json")
    assert j["lr"] == 0.0005 and j["steps"] == 20000 and j["width"] == 2048 and j["params"] == 15534796
    assert math.isfinite(j["val_bpc"]) and math.isfinite(j["test_bpc"])
    vals_v.append(j["val_bpc"]); vals_t.append(j["test_bpc"])
for key, vals in (("val_bpc", vals_v), ("test_bpc", vals_t)):
    checks.append((f"w2048 lr5e-4 20k {key} mean", abs(w2048agg[key]["mean"] - statistics.mean(vals)) < 1e-12, w2048agg[key]["mean"], statistics.mean(vals)))
    checks.append((f"w2048 lr5e-4 20k {key} std", abs(w2048agg[key]["std"] - statistics.stdev(vals)) < 1e-12, w2048agg[key]["std"], statistics.stdev(vals)))

# lr 5e-4 single-seed points already produced (seed replications may follow)
new_points = {
    "stepLM_enwik8_20m_w2048_in2_20k_lr0005_s0.json": (2.1957, 2.0134, 20000, 0.0005, 2048, 15534796),
    "stepLM_enwik8_20m_w1024_in2_5k_lr0005_s0.json": (2.3203, 2.1467, 5000, 0.0005, 1024, 6720204),
    "stepLM_enwik8_20m_w4096_in2_5k_lr0005_s0.json": (2.2579, 2.0793, 5000, 0.0005, 4096, 39455436),
    "stepLM_enwik8_20m_w2048_in2_40k_lr0005_s0.json": (2.1649, 1.9827, 40000, 0.0005, 2048, 15534796),
    "stepLM_enwik8_100m_w1024_in2_5k_lr0005_s0.json": (2.2320, 2.1996, 5000, 0.0005, 1024, 13481904),
    "stepLM_bytes_20m_w2048_in2_5k_lr0005_s0.json": (2.2521, 2.1168, 5000, 0.0005, 2048, 5259520),
    "stepLM_bytes_20m_w1024_in2_20k_lr0005_s0.json": (2.2051, 2.0704, 20000, 0.0005, 1024, 1581312),
    "stepLM_bytes_20m_w2048_in2_20k_lr0005_s0.json": (2.1762, 2.0376, 20000, 0.0005, 2048, 5259520),
    "stepLM_bytes_20m_w1024_in2_5k_lr0005_s0.json": (2.3029, 2.1704, 5000, 0.0005, 1024, 1581312),
    "stepLM_bytes_20m_w512_in2_5k_lr0005_s0.json": (2.4112, 2.2854, 5000, 0.0005, 512, 528640),
    "stepLM_bytes_20m_w320_in2_5k_lr0005_s0.json": (2.5559, 2.4372, 5000, 0.0005, 320, 269056),
}
for fn, (v, t, steps, lr, width, params) in new_points.items():
    j = load(fn)
    checks.append((f"{fn} finite val/test", bool(math.isfinite(j["val_bpc"]) and math.isfinite(j["test_bpc"])), (j["val_bpc"], j["test_bpc"]), "finite"))
    checks.append((f"{fn} rounded val/test", (round(j["val_bpc"], 4), round(j["test_bpc"], 4)) == (v, t), (round(j["val_bpc"], 4), round(j["test_bpc"], 4)), (v, t)))
    checks.append((f"{fn} config", (j["steps"], j["lr"], j["width"], j["params"]) == (steps, lr, width, params), (j["steps"], j["lr"], j["width"], j["params"]), (steps, lr, width, params)))

# byte-level Transformer baselines and accounting
for fn, (v, t, steps, params, wall) in {
    "tf_bytes_d384_L2_ff1024_ctx64_5k_s0.json": (2.3798, 2.2593, 5000, 2983680, 80.459),
    "tf_bytes_d384_L2_ff1024_ctx64_20k_s0.json": (2.1419, 1.9978, 20000, 2983680, 535.735),
}.items():
    j = load(fn)
    checks.append((f"{fn} config/finite", (math.isfinite(j["val_bpc"]), j["vocab"], j["params"], j["steps"], j["d"], j["layers"], j["ff"], j["ctx"]) == (True, 256, params, steps, 384, 2, 1024, 64),
                   (j["vocab"], j["params"], j["steps"], j["d"], j["layers"], j["ff"], j["ctx"]), (256, params, steps, 384, 2, 1024, 64)))
    checks.append((f"{fn} rounded val/test/wall", (round(j["val_bpc"], 4), round(j["test_bpc"], 4), round(j["wall_seconds"], 3)) == (v, t, wall),
                   (round(j["val_bpc"], 4), round(j["test_bpc"], 4), round(j["wall_seconds"], 3)), (v, t, wall)))
d512 = load("stepLM_bytes_distill_t2048_s512_20k_s0.json")
d320 = load("stepLM_bytes_distill_t2048_s320_20k_s0.json")
ba = load("bytes_accounting.json")
r5w2048 = ba["ratios_stepLM_over_TF_bytes_5k"]["w2048"]
checks.append(("distill w512 20k config/rounded", (d512["steps"], d512["temperature"], d512["alpha"], d512["student_width"], d512["params"], round(d512["val_bpc"], 4), round(d512["test_bpc"], 4)) == (20000, 2.0, 0.5, 512, 528640, 2.2966, 2.1546),
               (d512["steps"], d512["temperature"], d512["alpha"], d512["student_width"], d512["params"], round(d512["val_bpc"], 4), round(d512["test_bpc"], 4)), (20000, 2.0, 0.5, 512, 528640, 2.2966, 2.1546)))
checks.append(("distill w320 20k config/rounded", (d320["steps"], d320["temperature"], d320["alpha"], d320["student_width"], d320["params"], round(d320["val_bpc"], 4), round(d320["test_bpc"], 4)) == (20000, 2.0, 0.5, 320, 269056, 2.4857, 2.3344),
               (d320["steps"], d320["temperature"], d320["alpha"], d320["student_width"], d320["params"], round(d320["val_bpc"], 4), round(d320["test_bpc"], 4)), (20000, 2.0, 0.5, 320, 269056, 2.4857, 2.3344)))
r5w1024 = ba["ratios_stepLM_over_TF_bytes_5k"]["w1024"]
checks.append(("bytes accounting w2048 ratios", (round(r5w2048["params"], 3), round(r5w2048["mac_per_token"], 3), round(r5w2048["val_bpc_difference"], 4), round(r5w2048["test_bpc_difference"], 4), round(r5w2048["wall_ratio"], 2)) == (1.763, 3.022, -0.1277, -0.1425, 13.90),
               (round(r5w2048["params"], 3), round(r5w2048["mac_per_token"], 3), round(r5w2048["val_bpc_difference"], 4), round(r5w2048["test_bpc_difference"], 4), round(r5w2048["wall_ratio"], 2)), (1.763, 3.022, -0.1277, -0.1425, 13.90)))
checks.append(("bytes accounting w1024 ratios", (round(r5w1024["params"], 3), round(r5w1024["mac_per_token"], 3), round(r5w1024["val_bpc_difference"], 4), round(r5w1024["test_bpc_difference"], 4), round(r5w1024["wall_ratio"], 2)) == (0.530, 0.800, -0.0769, -0.0889, 13.59),
               (round(r5w1024["params"], 3), round(r5w1024["mac_per_token"], 3), round(r5w1024["val_bpc_difference"], 4), round(r5w1024["test_bpc_difference"], 4), round(r5w1024["wall_ratio"], 2)), (0.530, 0.800, -0.0769, -0.0889, 13.59)))
checks.append(("bytes accounting TF mac", (ba["tf_bytes_d384_L2_ff1024_ctx64"]["mac_per_token_at_ctx64"], ba["tf_bytes_d384_L2_ff1024_ctx64"]["kv_floats_at_ctx64"]) == (2949120, 98304),
               (ba["tf_bytes_d384_L2_ff1024_ctx64"]["mac_per_token_at_ctx64"], ba["tf_bytes_d384_L2_ff1024_ctx64"]["kv_floats_at_ctx64"]), (2949120, 98304)))
checks.append(("bytes accounting targets false", ba["targets"] == {"params_le_0.1x": False, "mac_le_0.1x": False, "speed_ge_3x": False}, ba["targets"], "all false"))
cos1024 = load("stepLM_bytes_cos_20m_w1024_in2_20k_lr0005_s0.json")
cos2048 = load("stepLM_bytes_cos_20m_w2048_in2_20k_lr0005_s0.json")
checks.append(("bytes cos w1024 20k config/rounded", (cos1024["steps"], cos1024["lr"], cos1024["lr_min"], cos1024["width"], cos1024["params"], round(cos1024["val_bpc"], 4), round(cos1024["test_bpc"], 4)) == (20000, 0.0005, 0.00005, 1024, 1581312, 2.0888, 1.9343),
               (cos1024["steps"], cos1024["lr"], cos1024["lr_min"], cos1024["width"], cos1024["params"], round(cos1024["val_bpc"], 4), round(cos1024["test_bpc"], 4)), (20000, 0.0005, 0.00005, 1024, 1581312, 2.0888, 1.9343)))
checks.append(("bytes cos w2048 20k config/rounded", (cos2048["steps"], cos2048["lr"], cos2048["lr_min"], cos2048["width"], cos2048["params"], round(cos2048["val_bpc"], 4), round(cos2048["test_bpc"], 4)) == (20000, 0.0005, 0.00005, 2048, 5259520, 2.0105, 1.8601),
               (cos2048["steps"], cos2048["lr"], cos2048["lr_min"], cos2048["width"], cos2048["params"], round(cos2048["val_bpc"], 4), round(cos2048["test_bpc"], 4)), (20000, 0.0005, 0.00005, 2048, 5259520, 2.0105, 1.8601)))
rcos = ba["ratios_stepLM_over_TF_bytes_cosine_20k"]
checks.append(("bytes accounting cosine 20k ratios w1024", (round(rcos["w1024"]["params"], 3), round(rcos["w1024"]["mac_per_token"], 3), round(rcos["w1024"]["val_bpc_difference"], 4), round(rcos["w1024"]["test_bpc_difference"], 4), round(rcos["w1024"]["wall_ratio"], 2)) == (0.530, 0.800, -0.0531, -0.0635, 9.99),
               (round(rcos["w1024"]["params"], 3), round(rcos["w1024"]["mac_per_token"], 3), round(rcos["w1024"]["val_bpc_difference"], 4), round(rcos["w1024"]["test_bpc_difference"], 4), round(rcos["w1024"]["wall_ratio"], 2)), (0.530, 0.800, -0.0531, -0.0635, 9.99)))
checks.append(("bytes accounting cosine 20k ratios w2048", (round(rcos["w2048"]["params"], 3), round(rcos["w2048"]["mac_per_token"], 3), round(rcos["w2048"]["val_bpc_difference"], 4), round(rcos["w2048"]["test_bpc_difference"], 4), round(rcos["w2048"]["wall_ratio"], 2)) == (1.763, 3.022, -0.1315, -0.1377, 10.16),
               (round(rcos["w2048"]["params"], 3), round(rcos["w2048"]["mac_per_token"], 3), round(rcos["w2048"]["val_bpc_difference"], 4), round(rcos["w2048"]["test_bpc_difference"], 4), round(rcos["w2048"]["wall_ratio"], 2)), (1.763, 3.022, -0.1315, -0.1377, 10.16)))
cos1024 = load("stepLM_bytes_cos_20m_w1024_in2_20k_lr0005_s0.json")
cos2048 = load("stepLM_bytes_cos_20m_w2048_in2_20k_lr0005_s0.json")
checks.append(("bytes cos w1024 20k config/rounded", (cos1024["steps"], cos1024["lr"], cos1024["lr_min"], cos1024["width"], cos1024["params"], round(cos1024["val_bpc"], 4), round(cos1024["test_bpc"], 4)) == (20000, 0.0005, 0.00005, 1024, 1581312, 2.0888, 1.9343),
               (cos1024["steps"], cos1024["lr"], cos1024["lr_min"], cos1024["width"], cos1024["params"], round(cos1024["val_bpc"], 4), round(cos1024["test_bpc"], 4)), (20000, 0.0005, 0.00005, 1024, 1581312, 2.0888, 1.9343)))
checks.append(("bytes cos w2048 20k config/rounded", (cos2048["steps"], cos2048["lr"], cos2048["lr_min"], cos2048["width"], cos2048["params"], round(cos2048["val_bpc"], 4), round(cos2048["test_bpc"], 4)) == (20000, 0.0005, 0.00005, 2048, 5259520, 2.0105, 1.8601),
               (cos2048["steps"], cos2048["lr"], cos2048["lr_min"], cos2048["width"], cos2048["params"], round(cos2048["val_bpc"], 4), round(cos2048["test_bpc"], 4)), (20000, 0.0005, 0.00005, 2048, 5259520, 2.0105, 1.8601)))
rcos = ba["ratios_stepLM_over_TF_bytes_cosine_20k"]
checks.append(("bytes accounting cosine 20k ratios w1024", (round(rcos["w1024"]["params"], 3), round(rcos["w1024"]["mac_per_token"], 3), round(rcos["w1024"]["val_bpc_difference"], 4), round(rcos["w1024"]["test_bpc_difference"], 4), round(rcos["w1024"]["wall_ratio"], 2)) == (0.530, 0.800, -0.0531, -0.0635, 9.99),
               (round(rcos["w1024"]["params"], 3), round(rcos["w1024"]["mac_per_token"], 3), round(rcos["w1024"]["val_bpc_difference"], 4), round(rcos["w1024"]["test_bpc_difference"], 4), round(rcos["w1024"]["wall_ratio"], 2)), (0.530, 0.800, -0.0531, -0.0635, 9.99)))
checks.append(("bytes accounting cosine 20k ratios w2048", (round(rcos["w2048"]["params"], 3), round(rcos["w2048"]["mac_per_token"], 3), round(rcos["w2048"]["val_bpc_difference"], 4), round(rcos["w2048"]["test_bpc_difference"], 4), round(rcos["w2048"]["wall_ratio"], 2)) == (1.763, 3.022, -0.1315, -0.1377, 10.16),
               (round(rcos["w2048"]["params"], 3), round(rcos["w2048"]["mac_per_token"], 3), round(rcos["w2048"]["val_bpc_difference"], 4), round(rcos["w2048"]["test_bpc_difference"], 4), round(rcos["w2048"]["wall_ratio"], 2)), (1.763, 3.022, -0.1315, -0.1377, 10.16)))
b20 = load("stepLM_bytes_20m_w1024_in2_20k_lr0005_s0.json")
checks.append(("bytes w1024 20k config/rounded", (b20["steps"], b20["lr"], b20["width"], b20["params"], round(b20["val_bpc"], 4), round(b20["test_bpc"], 4)) == (20000, 0.0005, 1024, 1581312, 2.2051, 2.0704),
               (b20["steps"], b20["lr"], b20["width"], b20["params"], round(b20["val_bpc"], 4), round(b20["test_bpc"], 4)), (20000, 0.0005, 1024, 1581312, 2.2051, 2.0704)))
r20 = ba["ratios_stepLM_over_TF_bytes_20k"]["w1024"]
checks.append(("bytes accounting 20k ratios", (round(r20["params"], 3), round(r20["mac_per_token"], 3), round(r20["val_bpc_difference"], 4), round(r20["test_bpc_difference"], 4), round(r20["wall_ratio"], 2)) == (0.530, 0.800, 0.0631, 0.0727, 7.28),
               (round(r20["params"], 3), round(r20["mac_per_token"], 3), round(r20["val_bpc_difference"], 4), round(r20["test_bpc_difference"], 4), round(r20["wall_ratio"], 2)), (0.530, 0.800, 0.0631, 0.0727, 7.28)))
r20b = ba["ratios_stepLM_over_TF_bytes_20k"]["w2048"]
checks.append(("bytes accounting 20k w2048 ratios", (round(r20b["params"], 3), round(r20b["mac_per_token"], 3), round(r20b["val_bpc_difference"], 4), round(r20b["test_bpc_difference"], 4), round(r20b["wall_ratio"], 2)) == (1.763, 3.022, 0.0343, 0.0398, 7.47),
               (round(r20b["params"], 3), round(r20b["mac_per_token"], 3), round(r20b["val_bpc_difference"], 4), round(r20b["test_bpc_difference"], 4), round(r20b["wall_ratio"], 2)), (1.763, 3.022, 0.0343, 0.0398, 7.47)))
n320 = ba["narrow_widths_5k"]["320"]["ratios_vs_tf_bytes_5k"]
checks.append(("bytes accounting w320 ratios", (round(n320["params"], 3), round(n320["mac_per_token"], 3), round(n320["val_bpc_difference"], 4), round(n320["test_bpc_difference"], 4), round(n320["wall_ratio"], 2)) == (0.090, 0.097, 0.1761, 0.1779, 11.23),
               (round(n320["params"], 3), round(n320["mac_per_token"], 3), round(n320["val_bpc_difference"], 4), round(n320["test_bpc_difference"], 4), round(n320["wall_ratio"], 2)), (0.090, 0.097, 0.1761, 0.1779, 11.23)))
n512 = ba["narrow_widths_5k"]["512"]["ratios_vs_tf_bytes_5k"]
checks.append(("bytes accounting w512 ratios", (round(n512["params"], 3), round(n512["mac_per_token"], 3), round(n512["val_bpc_difference"], 4), round(n512["test_bpc_difference"], 4), round(n512["wall_ratio"], 2)) == (0.177, 0.222, 0.0314, 0.0262, 11.34),
               (round(n512["params"], 3), round(n512["mac_per_token"], 3), round(n512["val_bpc_difference"], 4), round(n512["test_bpc_difference"], 4), round(n512["wall_ratio"], 2)), (0.177, 0.222, 0.0314, 0.0262, 11.34)))
ncos320 = ba["narrow_widths_cosine_20k"]["320"]
checks.append(("bytes accounting narrow cosine 20k w320", (round(ncos320["val_bpc"], 4), round(ncos320["test_bpc"], 4), round(ncos320["wall_seconds"], 2), ncos320["params"], ncos320["mac_per_token"],
               round(ncos320["ratios_vs_tf_bytes_5k"]["val_bpc_difference"], 4), round(ncos320["ratios_vs_tf_bytes_5k"]["test_bpc_difference"], 4),
               round(ncos320["ratios_vs_tf_bytes_5k"]["wall_ratio"], 2), round(ncos320["val_bpc_difference_vs_tf_bytes_20k"], 4),
               round(ncos320["test_bpc_difference_vs_tf_bytes_20k"], 4)) == (2.3971, 2.2679, 5792.91, 269056, 286720, 0.0173, 0.0086, 72.0, 0.2551, 0.2701),
               (round(ncos320["val_bpc"], 4), round(ncos320["test_bpc"], 4), round(ncos320["wall_seconds"], 2), ncos320["params"], ncos320["mac_per_token"],
               round(ncos320["ratios_vs_tf_bytes_5k"]["val_bpc_difference"], 4), round(ncos320["ratios_vs_tf_bytes_5k"]["test_bpc_difference"], 4),
               round(ncos320["ratios_vs_tf_bytes_5k"]["wall_ratio"], 2), round(ncos320["val_bpc_difference_vs_tf_bytes_20k"], 4),
               round(ncos320["test_bpc_difference_vs_tf_bytes_20k"], 4)), (2.3971, 2.2679, 5792.91, 269056, 286720, 0.0173, 0.0086, 72.0, 0.2551, 0.2701)))
ncos512 = ba["narrow_widths_cosine_20k"]["512"]
checks.append(("bytes accounting narrow cosine 20k w512", (round(ncos512["val_bpc"], 4), round(ncos512["test_bpc"], 4), round(ncos512["wall_seconds"], 2), ncos512["params"], ncos512["mac_per_token"],
               round(ncos512["ratios_vs_tf_bytes_5k"]["val_bpc_difference"], 4), round(ncos512["ratios_vs_tf_bytes_5k"]["test_bpc_difference"], 4),
               round(ncos512["ratios_vs_tf_bytes_5k"]["wall_ratio"], 2), round(ncos512["val_bpc_difference_vs_tf_bytes_20k"], 4),
               round(ncos512["test_bpc_difference_vs_tf_bytes_20k"], 4)) == (2.2372, 2.0951, 5820.11, 528640, 655360, -0.1426, -0.1642, 72.34, 0.0952, 0.0973),
               (round(ncos512["val_bpc"], 4), round(ncos512["test_bpc"], 4), round(ncos512["wall_seconds"], 2), ncos512["params"], ncos512["mac_per_token"],
               round(ncos512["ratios_vs_tf_bytes_5k"]["val_bpc_difference"], 4), round(ncos512["ratios_vs_tf_bytes_5k"]["test_bpc_difference"], 4),
               round(ncos512["ratios_vs_tf_bytes_5k"]["wall_ratio"], 2), round(ncos512["val_bpc_difference_vs_tf_bytes_20k"], 4),
               round(ncos512["test_bpc_difference_vs_tf_bytes_20k"], 4)), (2.2372, 2.0951, 5820.11, 528640, 655360, -0.1426, -0.1642, 72.34, 0.0952, 0.0973)))
cosagg = load("stepLM_bytes_cos_20m_w1024_in2_20k_lr0005_3seed_aggregate.json")
checks.append(("bytes cos w1024 20k 3seed aggregate", (round(cosagg["val_bpc"]["mean"], 4), round(cosagg["val_bpc"]["std"], 4), round(cosagg["test_bpc"]["mean"], 4), round(cosagg["test_bpc"]["std"], 4), round(cosagg["wall_seconds"]["mean"], 1)) == (2.0913, 0.0026, 1.9334, 0.0021, 4492.3),
               (round(cosagg["val_bpc"]["mean"], 4), round(cosagg["val_bpc"]["std"], 4), round(cosagg["test_bpc"]["mean"], 4), round(cosagg["test_bpc"]["std"], 4), round(cosagg["wall_seconds"]["mean"], 1)), (2.0913, 0.0026, 1.9334, 0.0021, 4492.3)))
cosagg2 = load("stepLM_bytes_cos_20m_w2048_in2_20k_lr0005_3seed_aggregate.json")
checks.append(("bytes cos w2048 20k 3seed aggregate", (round(cosagg2["val_bpc"]["mean"], 4), round(cosagg2["val_bpc"]["std"], 4), round(cosagg2["test_bpc"]["mean"], 4), round(cosagg2["test_bpc"]["std"], 4), round(cosagg2["wall_seconds"]["mean"], 1)) == (2.0144, 0.0036, 1.8562, 0.0034, 4905.8),
               (round(cosagg2["val_bpc"]["mean"], 4), round(cosagg2["val_bpc"]["std"], 4), round(cosagg2["test_bpc"]["mean"], 4), round(cosagg2["test_bpc"]["std"], 4), round(cosagg2["wall_seconds"]["mean"], 1)), (2.0144, 0.0036, 1.8562, 0.0034, 4905.8)))
in1 = load("stepLM_bytes_cos_20m_w1024_in1_20k_lr0005_s0.json")
checks.append(("bytes cos w1024 inner1 20k config/rounded", (in1["steps"], in1["lr"], in1["lr_min"], in1["inner_steps"], in1["width"], in1["params"], round(in1["val_bpc"], 4), round(in1["test_bpc"], 4)) == (20000, 0.0005, 0.00005, 1, 1024, 1581312, 2.1047, 1.9454),
               (in1["steps"], in1["lr"], in1["lr_min"], in1["inner_steps"], in1["width"], in1["params"], round(in1["val_bpc"], 4), round(in1["test_bpc"], 4)), (20000, 0.0005, 0.00005, 1, 1024, 1581312, 2.1047, 1.9454)))
rin1 = ba["ratios_stepLM_over_TF_bytes_inner1_cosine_20k"]["w1024"]
checks.append(("bytes accounting inner1 cosine 20k ratios", (round(rin1["params"], 3), round(rin1["mac_per_token"], 3), round(rin1["val_bpc_difference"], 4), round(rin1["test_bpc_difference"], 4), round(rin1["wall_ratio"], 2)) == (0.530, 0.400, -0.0373, -0.0524, 3.93),
               (round(rin1["params"], 3), round(rin1["mac_per_token"], 3), round(rin1["val_bpc_difference"], 4), round(rin1["test_bpc_difference"], 4), round(rin1["wall_ratio"], 2)), (0.530, 0.400, -0.0373, -0.0524, 3.93)))
ncos512 = ba["narrow_widths_cosine_20k"]["512"]
for fn, (v, t, w) in {
    "stepLM_bytes_cos_20m_w320_in2_40k_lr0005_s0.json": (2.3360, 2.1998, 320),
    "stepLM_bytes_cos_20m_w512_in2_40k_lr0005_s0.json": (2.1816, 2.0384, 512),
}.items():
    j = load(fn)
    checks.append((f"{fn} config/rounded", (j["steps"], j["lr"], j["lr_min"], j["width"], j["params"], round(j["val_bpc"], 4), round(j["test_bpc"], 4)) == (40000, 0.0005, 0.000025, w, j["params"], v, t),
                   (j["steps"], j["lr"], j["lr_min"], j["width"], j["params"], round(j["val_bpc"], 4), round(j["test_bpc"], 4)), (40000, 0.0005, 0.000025, w, j["params"], v, t)))
n40 = ba["narrow_widths_cosine_40k"]
for w, (dv, dt) in {"320": (0.1941, 0.2020), "512": (0.0397, 0.0406)}.items():
    r = n40[w]
    checks.append((f"bytes accounting narrow cosine 40k w{w}", (round(r["val_bpc"], 4), round(r["test_bpc"], 4), round(r["wall_seconds"], 2), r["params"], r["mac_per_token"],
                   round(r["val_bpc_difference_vs_tf_bytes_20k"], 4), round(r["test_bpc_difference_vs_tf_bytes_20k"], 4)) == ({"320": 2.3360, "512": 2.1816}[w], {"320": 2.1998, "512": 2.0384}[w], round(r["wall_seconds"], 2), r["params"], r["mac_per_token"], dv, dt),
                   (round(r["val_bpc"], 4), round(r["test_bpc"], 4), round(r["wall_seconds"], 2), r["params"], r["mac_per_token"],
                   round(r["val_bpc_difference_vs_tf_bytes_20k"], 4), round(r["test_bpc_difference_vs_tf_bytes_20k"], 4)), ({"320": 2.3360, "512": 2.1816}[w], {"320": 2.1998, "512": 2.0384}[w], round(r["wall_seconds"], 2), r["params"], r["mac_per_token"], dv, dt)))
sb = load("inference_speed_bench_bytes.json")
checks.append(("bytes speed bench params/ratios", (sb["step_lm_w1024_params"], sb["step_lm_w2048_params"], sb["tf_d384_bytes_params"], round(sb["speed_ratio_stepLM_w1024_over_TF"], 2), round(sb["speed_ratio_stepLM_w2048_over_TF"], 2)) == (1581312, 5259520, 2983680, 5.56, 14.55),
               (sb["step_lm_w1024_params"], sb["step_lm_w2048_params"], sb["tf_d384_bytes_params"], round(sb["speed_ratio_stepLM_w1024_over_TF"], 2), round(sb["speed_ratio_stepLM_w2048_over_TF"], 2)), (1581312, 5259520, 2983680, 5.56, 14.55)))
checks.append(("bytes speed bench cpu batch1 seq64", (sb["device"], sb["threads"], sb["batch"], sb["seq"], sb["random_weights"]) == ("cpu", 1, 1, 64, True),
               (sb["device"], sb["threads"], sb["batch"], sb["seq"], sb["random_weights"]), ("cpu", 1, 1, 64, True)))
tg = load("target_gap_analysis.json")
checks.append(("target gap width limits", (tg["targets"]["tf_bytes_d384"]["joint_max_width_both_le_10pct"], tg["targets"]["tf_char_d384"]["joint_max_width_both_le_10pct"], tg["targets"]["tf_char_d768"]["joint_max_width_both_le_10pct"]) == (325, 382, 754),
               (tg["targets"]["tf_bytes_d384"]["joint_max_width_both_le_10pct"], tg["targets"]["tf_char_d384"]["joint_max_width_both_le_10pct"], tg["targets"]["tf_char_d768"]["joint_max_width_both_le_10pct"]), (325, 382, 754)))
checks.append(("target gap w320/w1024", (round(tg["widths"]["320"]["params_ratio_vs_tf_bytes"], 4), round(tg["widths"]["320"]["mac_ratio_vs_tf_bytes"], 4), round(tg["widths"]["1024"]["params_ratio_vs_tf_bytes"], 3), round(tg["widths"]["1024"]["mac_ratio_vs_tf_bytes"], 3)) == (0.0902, 0.0972, 0.530, 0.800),
               (round(tg["widths"]["320"]["params_ratio_vs_tf_bytes"], 4), round(tg["widths"]["320"]["mac_ratio_vs_tf_bytes"], 4), round(tg["widths"]["1024"]["params_ratio_vs_tf_bytes"], 3), round(tg["widths"]["1024"]["mac_ratio_vs_tf_bytes"], 3)), (0.0902, 0.0972, 0.530, 0.800)))
checks.append(("target gap speedup", (round(tg["speed_gap"]["required_speedup_for_3x_faster_w1024"], 2), round(tg["speed_gap"]["required_speedup_for_3x_faster_w2048"], 2)) == (16.69, 43.66),
               (round(tg["speed_gap"]["required_speedup_for_3x_faster_w1024"], 2), round(tg["speed_gap"]["required_speedup_for_3x_faster_w2048"], 2)), (16.69, 43.66)))

# w448/w896 K=8 seed0 capacity files (single seed) and header discrepancy note
for w, lv in ((448, 204288), (896, 809984)):
    j = load(f"arc_world_v20_w{w}_K8_s0.json")
    row = j["rows"][0]
    checks.append((f"w{w} K8 row", (row["width"], row["k"], row["seed"], row["exact_pattern_rate"], row["mean_pixel_acc"], row["learned_values"]) == (w, 8, 0, 1.0, 1.0, lv),
                   (row["width"], row["k"], row["seed"], row["exact_pattern_rate"], row["learned_values"]), (w, 8, 0, 1.0, lv)))

# weight-tied negative result
tied = load("stepLM_enwik8_20m_w2048_in2_5k_lr0005_tie_s0.json")
checks.append(("tied finite val/test", bool(math.isfinite(tied["val_bpc"]) and math.isfinite(tied["test_bpc"])), (tied["val_bpc"], tied["test_bpc"]), "finite"))
checks.append(("tied flag/params/config", (tied.get("tie") is True, tied["params"], tied["steps"], tied["lr"], tied["width"]) == (True, 9874124, 5000, 0.0005, 2048),
               (tied.get("tie"), tied["params"], tied["steps"], tied["lr"], tied["width"]), (True, 9874124, 5000, 0.0005, 2048)))
checks.append(("tied rounded val/test", (round(tied["val_bpc"], 4), round(tied["test_bpc"], 4)) == (2.9089, 2.7737),
               (round(tied["val_bpc"], 4), round(tied["test_bpc"], 4)), (2.9089, 2.7737)))

# same-20MB Transformer baseline
tf = load("tf_d768_L2_ff2048_ctx64_5k_s0.json")
checks.append(("tf finite val/test", bool(math.isfinite(tf["val_bpc"]) and math.isfinite(tf["test_bpc"])), (tf["val_bpc"], tf["test_bpc"]), "finite"))
checks.append(("tf config", (tf["params"], tf["d"], tf["layers"], tf["ff"], tf["ctx"], tf["steps"], tf["lr"]) == (15326924, 768, 2, 2048, 64, 5000, 0.0003),
               (tf["params"], tf["d"], tf["layers"], tf["ff"], tf["ctx"], tf["steps"], tf["lr"]), (15326924, 768, 2, 2048, 64, 5000, 0.0003)))
checks.append(("tf rounded val/test", (round(tf["val_bpc"], 4), round(tf["test_bpc"], 4)) == (2.2831, 2.1156),
               (round(tf["val_bpc"], 4), round(tf["test_bpc"], 4)), (2.2831, 2.1156)))
tf20 = load("tf_d768_L2_ff2048_ctx64_20k_s0.json")
checks.append(("tf20 config", (tf20["params"], tf20["steps"], tf20["lr"], tf20["d"], tf20["layers"], tf20["ff"], tf20["ctx"]) == (15326924, 20000, 0.0003, 768, 2, 2048, 64),
               (tf20["params"], tf20["steps"], tf20["lr"]), (15326924, 20000, 0.0003)))
checks.append(("tf20 finite/rounded", (math.isfinite(tf20["val_bpc"]), round(tf20["val_bpc"], 4), round(tf20["test_bpc"], 4)) == (True, 2.0728, 1.8933),
               (round(tf20["val_bpc"], 4), round(tf20["test_bpc"], 4)), (2.0728, 1.8933)))
tf384 = load("tf_d384_L2_ff1024_ctx64_20k_s0.json")
checks.append(("tf384 config", (tf384["params"], tf384["steps"], tf384["lr"], tf384["d"], tf384["layers"], tf384["ff"], tf384["ctx"]) == (4912332, 20000, 0.0003, 384, 2, 1024, 64),
               (tf384["params"], tf384["steps"], tf384["lr"], tf384["d"]), (4912332, 20000, 0.0003, 384)))
checks.append(("tf384 finite/rounded", (math.isfinite(tf384["val_bpc"]), round(tf384["val_bpc"], 4), round(tf384["test_bpc"], 4)) == (True, 2.1693, 1.9954),
               (round(tf384["val_bpc"], 4), round(tf384["test_bpc"], 4)), (2.1693, 1.9954)))
eq = load("equal_quality_d384_vs_steplm.json")
checks.append(("equal_quality ratios", (round(eq["ratios_stepLM_over_TF"]["params"], 3), round(eq["ratios_stepLM_over_TF"]["mac_per_token"], 3)) == (3.162, 3.591),
               (round(eq["ratios_stepLM_over_TF"]["params"], 3), round(eq["ratios_stepLM_over_TF"]["mac_per_token"], 3)), (3.162, 3.591)))
r40 = eq["step_lm_w2048_40k_lr5e-4"]["ratios_vs_tf_d384_20k_3seed"]
checks.append(("equal_quality 40k ratios", (round(r40["params"], 3), round(r40["mac_per_token"], 3), round(r40["wall_ratio_vs_mean"], 2)) == (3.162, 3.591, 24.41),
               (round(r40["params"], 3), round(r40["mac_per_token"], 3), round(r40["wall_ratio_vs_mean"], 2)), (3.162, 3.591, 24.41)))
tfagg = load("tf_d384_L2_ff1024_ctx64_20k_3seed_aggregate.json")
checks.append(("tf384 3seed values", (round(tfagg["val_bpc"]["mean"], 4), round(tfagg["val_bpc"]["std"], 4), round(tfagg["test_bpc"]["mean"], 4), round(tfagg["test_bpc"]["std"], 4)) == (2.1662, 0.0086, 1.9873, 0.0097),
               (round(tfagg["val_bpc"]["mean"], 4), round(tfagg["val_bpc"]["std"], 4), round(tfagg["test_bpc"]["mean"], 4), round(tfagg["test_bpc"]["std"], 4)), (2.1662, 0.0086, 1.9873, 0.0097)))

# docs text references
readme = (ROOT / "README.md").read_text(encoding="utf-8")
for needle in ["2.340", "2.287", "2.267", "2.172", "2.111", "2.101", "15,534,796", "2.369", "2.2635", "2.0935",
               "2.1957", "2.0134", "2.3203", "2.1467", "2.3199", "2.1469", "2.1942", "2.0127",
               "2.2579", "2.0793", "2.9089", "2.7737", "2.2320", "2.1996", "2.2831", "2.1156",
               "2.0728", "1.8933", "4,912,332", "3,912,192", "2.1693", "1.9954", "2.1662", "1.9873",
               "2.1649", "1.9827", "2.2521", "2.1168", "2.3029", "2.1704", "5,259,520", "8,912,896", "1,581,312", "2,359,296",
               "2.3798", "2.2593", "2.1419", "1.9978", "2,983,680", "2,949,120", "1.763", "3.022", "0.530", "0.800",
               "2.2051", "2.0704", "2.1762", "2.0376", "2.5559", "2.4372", "2.4112", "2.2854",
               "2.0888", "1.9343", "2.0105", "1.8601", "9.99x", "10.16x", "7.28x", "7.47x",
               "2.2966", "2.1546", "2.4857", "2.3344",
               "widths 448 and 896", "204,288", "809,984"]:
    checks.append((f"README contains {needle}", needle in readme, needle in readme, True))

# --- Derived architecture exploration (Wave 9-14, 2026-12-28) ---
# All are derived architectures (NOT Original ARC), single seed unless noted,
# 2000-step short-horizon comparisons. Budgets: params<=298368, MAC<=294912.

_k3 = load("mm_lr_v3_K3_M3_D240_lr3e-3.json")
checks.append(("mm K3_M3_D240 lr3e-3 config/budget/values",
               (round(_k3["val_bpc"], 4), round(_k3["test_bpc"], 4), _k3["params"],
                _k3["mac_per_token_approx"], _k3["trainer"], _k3["steps"], _k3["lr"],
                _k3["D"], _k3["n_mats"], _k3["inner"], _k3["within_target_params"],
                _k3["within_target_mac"]) ==
               (2.5139, 2.3924, 296176, 234240, "cuda_graph_v1", 2000, 0.003, 240, 3, 3, True, True),
               (round(_k3["val_bpc"], 4), round(_k3["test_bpc"], 4), _k3["params"],
                _k3["mac_per_token_approx"], _k3["within_target_params"], _k3["within_target_mac"]),
               (2.5139, 2.3924, 296176, 234240, True, True)))

import statistics as _stats
_m3v = [load(f)["val_bpc"] for f in ("mm_lr_v3_K3_M3_D240_lr3e-3.json",
                                      "mm_opt_v1_seed1_lr3e-3.json",
                                      "mm_opt_v1_seed2_lr3e-3.json")]
_m3t = [load(f)["test_bpc"] for f in ("mm_lr_v3_K3_M3_D240_lr3e-3.json",
                                      "mm_opt_v1_seed1_lr3e-3.json",
                                      "mm_opt_v1_seed2_lr3e-3.json")]
checks.append(("mm K3_M3_D240 3-seed mean/sd",
               (round(_stats.mean(_m3v), 4), round(_stats.stdev(_m3v), 4),
                round(_stats.mean(_m3t), 4), round(_stats.stdev(_m3t), 4)) ==
               (2.5073, 0.0057, 2.3989, 0.0094),
               (round(_stats.mean(_m3v), 4), round(_stats.stdev(_m3v), 4),
                round(_stats.mean(_m3t), 4), round(_stats.stdev(_m3t), 4)),
               (2.5073, 0.0057, 2.3989, 0.0094)))

_m2v = [load(f)["val_bpc"] for f in ("mm_controls_v1_K3_M2_D273.json",
                                      "mm_confirm_v1_K3_M2_D273_seed1.json",
                                      "mm_confirm_v1_K3_M2_D273_seed2.json")]
_m2t = [load(f)["test_bpc"] for f in ("mm_controls_v1_K3_M2_D273.json",
                                      "mm_confirm_v1_K3_M2_D273_seed1.json",
                                      "mm_confirm_v1_K3_M2_D273_seed2.json")]
_m2j = load("mm_controls_v1_K3_M2_D273.json")
checks.append(("mm K3_M2_D273 3-seed mean/sd + budget",
               (round(_stats.mean(_m2v), 4), round(_stats.stdev(_m2v), 4),
                round(_stats.mean(_m2t), 4), round(_stats.stdev(_m2t), 4),
                _m2j["params"], _m2j["mac_per_token_approx"],
                bool(_m2j["within_target_params"] and _m2j["within_target_mac"])) ==
               (2.5053, 0.0013, 2.3944, 0.0020, 289363, 293475, True),
               (round(_stats.mean(_m2v), 4), round(_stats.stdev(_m2v), 4),
                round(_stats.mean(_m2t), 4), round(_stats.stdev(_m2t), 4),
                _m2j["params"], _m2j["mac_per_token_approx"]),
               (2.5053, 0.0013, 2.3944, 0.0020, 289363, 293475)))

_tie3 = load("mm_confirm_v1_Tied_M1_K3_D273_lr3e-3.json")
checks.append(("mm tied-matrix control lr3e-3 vs independent M2",
               (round(_tie3["val_bpc"], 4), round(_tie3["test_bpc"], 4), _tie3["params"],
                _tie3["mac_per_token_approx"],
                round(_m2j["val_bpc"] - _tie3["val_bpc"], 4),
                round(_m2j["test_bpc"] - _tie3["test_bpc"], 4)) ==
               (2.6035, 2.4829, 214834, 293475, -0.0983, -0.0898),
               (round(_tie3["val_bpc"], 4), round(_tie3["test_bpc"], 4),
                round(_m2j["val_bpc"] - _tie3["val_bpc"], 4),
                round(_m2j["test_bpc"] - _tie3["test_bpc"], 4)),
               (2.6035, 2.4829, -0.0983, -0.0898)))

_tie1 = load("mm_lr_v2_Tied_M1_K3_D273_lr1e-3.json")
_m2_1 = load("mm_lr_v2_K3_M2_D273_lr1e-3.json")
checks.append(("mm tied-matrix control lr1e-3 vs M2",
               (round(_tie1["val_bpc"], 4), round(_tie1["test_bpc"], 4),
                round(_m2_1["val_bpc"], 4), round(_m2_1["test_bpc"], 4)) ==
               (2.7318, 2.6297, 2.5987, 2.4846),
               (round(_tie1["val_bpc"], 4), round(_tie1["test_bpc"], 4),
                round(_m2_1["val_bpc"], 4), round(_m2_1["test_bpc"], 4)),
               (2.7318, 2.6297, 2.5987, 2.4846)))

# LR sweep at fixed K3_M3_D240 shape
_lr_files = {
    "mm_lr_v2_K3_M3_D240_lr1e-3.json": (2.5936, 2.4738),
    "mm_lr_v2_K3_M3_D240_lr1.5e-3.json": (2.5481, 2.4398),
    "mm_lr_v2_K3_M3_D240_lr2e-3.json": (2.5296, 2.4069),
    "mm_lr_v3_K3_M3_D240_lr2.5e-3.json": (2.5200, 2.4070),
    "mm_lr_v3_K3_M3_D240_lr3e-3.json": (2.5139, 2.3924),
    "mm_lr_v5_K3_M3_D240_lr4e-3.json": (2.5145, 2.3994),
    "mm_lr_v5_K3_M3_D240_lr6e-3.json": (2.5332, 2.4246),
}
_lr_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
           for f, exp in _lr_files.items()
           if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("mm LR sweep values lr1e-3..6e-3", not _lr_bad, _lr_bad, []))

# Long horizon runs (K3_M3_D240, seed0)
for _sfx, _exp in (("5k", (2.3773, 2.2592)), ("10k", (2.3063, 2.1949)),
                   ("20k", (2.2489, 2.1267)), ("40k", (2.2018, 2.0870))):
    _fj = load(f"mm_long_v1_K3_M3_D240_lr3e-3_{_sfx}.json")
    checks.append((f"mm long {_sfx} values/budget",
                   (round(_fj["val_bpc"], 4), round(_fj["test_bpc"], 4), _fj["params"],
                    _fj["mac_per_token_approx"], _fj["seed"], _fj["trainer"]) ==
                   (_exp[0], _exp[1], 296176, 234240, 0, "cuda_graph_v1"),
                   (round(_fj["val_bpc"], 4), round(_fj["test_bpc"], 4), _fj["params"]),
                   (_exp[0], _exp[1], 296176)))

# Controls and optimizer micro-sweep
_ctrl_expected = {
    "mm_controls_v1_K4_M3_D240.json": (2.5244, 2.4103),
    "mm_controls_v1_swish.json": (2.5278, 2.4168),
    "mm_controls_v1_feedback2.json": (2.5206, 2.4105),
    "mm_controls_v1_residual.json": (3.3235, 3.2390),
    "mm_opt_v1_beta2_0.95_lr3e-3.json": (2.5220, 2.4114),
    "mm_opt_v1_beta2_0.99_lr3e-3.json": (2.5146, 2.3991),
    "mm_opt_v1_beta1_0.95_lr3e-3.json": (2.5319, 2.4220),
    "mm_opt_v1_min0_lr3e-3.json": (2.5190, 2.4036),
    "mm_opt_v1_min1.5e-4_lr3e-3.json": (2.5123, 2.3925),
    "mm_lr_v3_K3_M3_D240_lr2e-3_min4e-4.json": (2.5374, 2.4169),
    "mm_lr_v4_K3_M3_D240_lr3e-3_min6e-4.json": (2.5264, 2.4053),
    "mm_lr_v3_K3_M3_D240_lr2e-3_warmup100.json": (2.5269, 2.4166),
    "mm_bottleneck_v1_K3_M3_D258_e62.json": (2.5773, 2.4558),
    "mm_bottleneck_v2_K3_M3_D258_e62_lr2e-3.json": (2.5169, 2.4047),
    "mm_lr_v4_K3_M3_D258_e62_lr3e-3.json": (2.5163, 2.4055),
    "mm_bottleneck_v2_K3_M3_D240_e113_lr2e-3.json": (2.5298, 2.4222),
    "mm_diagonal_v1_K3_M3_D240.json": (2.7244, 2.6184),
    "mm_sweep_v1_pair_inner3_D273.json": (2.7366, 2.6385),
}
_ctrl_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
             for f, exp in _ctrl_expected.items()
             if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("mm controls/opt/bottleneck values", not _ctrl_bad, _ctrl_bad, []))

# Preserved failure JSONs from CUDA illegal memory access (do not fabricate)
_err = load("mm_sweep_v1_triple_inner5_D218.json")
checks.append(("mm failed config preserved as error",
               (_err["val_bpc"] is None and isinstance(_err["error"], str)
                and "illegal memory access" in _err["error"]) is True,
               (_err["val_bpc"], (_err["error"] or "")[:48]),
               (None, "illegal memory access")))

# Same-batch TF bytes d384 baseline runs
_tf_new = {
    "tf_bytes_d384_L2_ff1024_ctx64_2000_b16_lr0p0003_s0.json": (2.7932, 2.7091),
    "tf_bytes_d384_L2_ff1024_ctx64_2000_b16_lr0p001_s0.json": (2.6323, 2.5353),
    "tf_bytes_d384_L2_ff1024_ctx64_2000_b16_lr0p003_s0.json": (2.8356, 2.7688),
    "tf_bytes_d384_L2_ff1024_ctx64_5000_b16_lr0p0003_s0.json": (2.4854, 2.3827),
    "tf_bytes_d384_L2_ff1024_ctx64_5000_b16_lr0p001_s0.json": (2.3977, 2.2901),
    "tf_bytes_d384_L2_ff1024_ctx64_5000_b16_lr0p003_s0.json": (2.5472, 2.4580),
    "tf_bytes_d384_L2_ff1024_ctx64_5k_b32_lr0p001_s0.json": (2.2824, 2.1554),
}
_tf_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4), load(f)["params"])
           for f, exp in _tf_new.items()
           if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp
           or load(f)["params"] != 2983680]
checks.append(("TF bytes d384 b16/b32 runs", not _tf_bad, _tf_bad, []))

# Dynamic consistency + budget check over all new derived-architecture results
_glob_pats = ["mm_*_v*.json", "lr_transfer_v1_*.json", "oneside_inner2_v1_*.json",
              "both_inner2_v1_*.json", "dense_variants_v1_*.json",
              "mm_inbot_resnorm_v1_*.json", "lowrank_mm_v1_*.json",
              "mm_frontier_v1_*.json", "mm_k2_validate_v1_*.json"]
_n_ok = 0
_bad_study = []
for _pat in _glob_pats:
    for _f in sorted(R.glob(_pat)):
        if _f.name.endswith("_summary.json"):
            continue
        _jj = json.loads(_f.read_text(encoding="utf-8"))
        if _jj.get("error") is not None or _jj.get("val_bpc") is None:
            continue
        _cv = abs(_jj["val_bpc"] - _jj["val_ce"] / math.log(2.0)) < 1e-9
        _ct = abs(_jj["test_bpc"] - _jj["test_ce"] / math.log(2.0)) < 1e-9
        _bud = (_jj["params"] <= 298368 and _jj["mac_per_token_approx"] <= 294912
                and _jj.get("within_target_params") is True
                and _jj.get("within_target_mac") is True)
        if _cv and _ct and _bud:
            _n_ok += 1
        else:
            _bad_study.append(_f.name)
checks.append(("all new derived study JSONs consistent + within budget",
               _n_ok >= 60 and not _bad_study, (_n_ok, _bad_study[:3]), (">=60", [])))

# Speed benchmark JSON (accounting + internally consistent speedup ratios)
_sp = load("inference_speed_mm_v1.json")
checks.append(("mm speed bench accounting",
               (_sp["mm_params"], _sp["mm_mac_per_token"], _sp["tf_params"],
                _sp["batch"], _sp["seq"]) == (296176, 234240, 2983680, 1, 64),
               (_sp["mm_params"], _sp["mm_mac_per_token"], _sp["tf_params"]),
               (296176, 234240, 2983680)))
for _mode in ("eager", "graph"):
    if f"mm_{_mode}_seconds_per_batch" in _sp and f"tf_{_mode}_seconds_per_batch" in _sp:
        _ratio = _sp[f"tf_{_mode}_seconds_per_batch"] / _sp[f"mm_{_mode}_seconds_per_batch"]
        checks.append((f"mm speed bench {_mode} ratio consistent",
                       abs(_sp[f"speedup_mm_over_tf_{_mode}"] - _ratio) < 1e-9,
                       round(_ratio, 4), round(_sp[f"speedup_mm_over_tf_{_mode}"], 4)))
_ratio_e = _sp["tf_eager_seconds_per_batch"] / _sp["mm_eager_seconds_per_batch"]
checks.append(("mm speed eager ratio matches", abs(_sp["speedup_mm_over_tf_eager"] - _ratio_e) < 1e-9,
               round(_ratio_e, 5), round(_sp["speedup_mm_over_tf_eager"], 5)))
checks.append(("mm speed: CUDA graph faster than eager but speed>=3x NOT met",
               (_sp["mm_graph_seconds_per_batch"] < _sp["mm_eager_seconds_per_batch"]
                and _sp["mm_graph_seconds_per_batch"] > _sp["tf_eager_seconds_per_batch"]
                and _sp["speedup_mm_over_tf_eager"] < 1.0 / 3.0
                and "tf_graph_error" in _sp) is True,
               (round(_sp["mm_eager_seconds_per_batch"], 5),
                round(_sp["mm_graph_seconds_per_batch"], 5),
                round(_sp["tf_eager_seconds_per_batch"], 5),
                round(_sp["speedup_mm_over_tf_eager"], 5)), "graph<eager, graph>tf_eager, speedup<1/3"))

# Docs mention the headline derived-architecture results + limits
_mm_log = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["K3_M3_D240", "K3_M2_D273", "296,176", "234,240", "289,363", "293,475",
                "2.5139", "2.3924", "2.5052", "2.3931", "2.3773", "2.2592",
                "2.3063", "2.1949", "2.2489", "2.1267", "2.2018", "2.0870",
                "2.6035", "2.4829", "3.3235", "0.15397", "0.00221", "69.7x",
                "Original ARC ではない", "single seed", "NOT_VERIFIED"]:
    checks.append((f"HP_ARCH log contains {_needle}", _needle in _mm_log, _needle in _mm_log, True))
_mm_readme = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["HP_ARCH_EXPLORATION_LOG.md", "2.5073", "2.3989", "2.5053", "2.3944",
                "2.2018/2.0870", "69.7x", "NOT_VERIFIED"]:
    checks.append((f"README contains derived summary {_needle}", _needle in _mm_readme, _needle in _mm_readme, True))
_explog = (ROOT / "EXPERIMENT_LIST.md").read_text(encoding="utf-8")
_expdt = (ROOT / "MAIN_TASK_CHECKLIST.md").read_text(encoding="utf-8")
checks.append(("EXPERIMENT_LIST derived section", "Phase 7" in _explog and "2.2018/2.0870" in _explog and "0.15397" in _explog, True, True))
checks.append(("MAIN_TASK_CHECKLIST derived row", "V76" in _expdt and "2.5073" in _expdt and "0.15397" in _expdt, True, True))

# --- Wave 15 follow-ups: EMA, long horizon, controls, fused kernel ---
_m3e = ["mm_opt_v2_d240_ema0.99.json", "mm_ema_v1_d240_ema0.99_seed1.json",
        "mm_ema_v1_d240_ema0.99_seed2.json"]
_m3ev = [load(f)["val_bpc"] for f in _m3e]
_m3et = [load(f)["test_bpc"] for f in _m3e]
checks.append(("M3 EMA 0.99 2k 3-seed stats",
               (round(_stats.mean(_m3ev), 4), round(_stats.stdev(_m3ev), 4),
                round(_stats.mean(_m3et), 4), round(_stats.stdev(_m3et), 4)) ==
               (2.4988, 0.0042, 2.3915, 0.0118),
               (round(_stats.mean(_m3ev), 4), round(_stats.stdev(_m3ev), 4),
                round(_stats.mean(_m3et), 4), round(_stats.stdev(_m3et), 4)),
               (2.4988, 0.0042, 2.3915, 0.0118)))

_m2e5 = ["mm_long_v3_K3_M2_D273_ema0.99_5k.json",
         "mm_long_confirm_v1_M2_D273_ema0.99_5k_seed1.json",
         "mm_long_confirm_v1_M2_D273_ema0.99_5k_seed2.json"]
_m2e5v = [load(f)["val_bpc"] for f in _m2e5]
_m2e5t = [load(f)["test_bpc"] for f in _m2e5]
checks.append(("M2 EMA 0.99 5k 3-seed stats",
               (round(_stats.mean(_m2e5v), 4), round(_stats.stdev(_m2e5v), 4),
                round(_stats.mean(_m2e5t), 4), round(_stats.stdev(_m2e5t), 4)) ==
               (2.3700, 0.0055, 2.2552, 0.0121),
               (round(_stats.mean(_m2e5v), 4), round(_stats.stdev(_m2e5v), 4),
                round(_stats.mean(_m2e5t), 4), round(_stats.stdev(_m2e5t), 4)),
               (2.3700, 0.0055, 2.2552, 0.0121)))

_w15 = {
    "mm_ema_v1_M2_D273_ema0.99.json": (2.4968, 2.3847),
    "mm_long_confirm_v1_M2_D273_ema0.99_10k.json": (2.2930, 2.1795),
    "mm_long_confirm_v1_M3_D240_ema0.99_5k_seed1.json": (2.3668, 2.2554),
    "mm_long_40k_ema_v1_K3_M2_D273_ema0.99_40k.json": (2.2052, 2.0875),
    "mm_long_v3_K3_M3_D240_ema0.99_5k.json": (2.3695, 2.2510),
    "mm_opt_v2_d240_wd0.01.json": (2.5112, 2.3904),
    "mm_opt_v2_d240_wd0.1.json": (2.5205, 2.4098),
    "mm_opt_v2_d240_ema0.995.json": (2.5065, 2.3896),
    "mm_opt_v2_tie_io_M3_D273.json": (3.0010, 2.9313),
    "mm_opt_v2_K4_M4_D216.json": (2.5366, 2.4295),
    "mm_opt_v2_feedback0.json": (2.5144, 2.4050),
    "mm_ema_v1_d240_ema0.98.json": (2.5038, 2.3855),
    "mm_ema_v1_d240_ema0.97.json": (2.5050, 2.3863),
    "mm_ema_v1_d240_ema0.99_seed1.json": (2.4948, 2.3840),
    "mm_ema_v1_d240_ema0.99_seed2.json": (2.4983, 2.4051),
    "mm_ema_v1_d240_ema0.99_wd0.01.json": (2.5009, 2.3838),
    "mm_long_v2_K3_M3_D240_lr1.5e-3_5k.json": (2.3936, 2.2759),
    "mm_long_v2_K3_M3_D240_lr2e-3_5k.json": (2.3840, 2.2644),
    "mm_long_v2_K3_M3_D240_lr2.5e-3_5k.json": (2.3820, 2.2685),
    "mm_long_v2_K3_M2_D273_lr3e-3_5k.json": (2.3751, 2.2507),
    "mm_long_v2_K3_M2_D273_lr3e-3_10k.json": (2.2994, 2.1862),
    "mm_long_v3_K3_M2_D273_ema0.99_5k.json": (2.3653, 2.2412),
    "mm_emb_v1_emb0.5.json": (2.5000, 2.3921),
    "mm_emb_v1_emb0.75.json": (2.5009, 2.3893),
    "mm_emb_v1_emb1.5.json": (2.5204, 2.4190),
    "mm_cycle_v1_M2_D273_K3_cont.json": (2.6932, 2.5991),
}
_w15_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
            for f, exp in _w15.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("Wave 15 result values", not _w15_bad, _w15_bad, []))

_err2 = load("mm_long_v3_K3_M3_D240_ema0.99_10k.json")
checks.append(("Wave 15 CUDA failure preserved",
               (_err2["val_bpc"] is None and "illegal memory access" in (_err2["error"] or "")) is True,
               (_err2["val_bpc"], (_err2["error"] or "")[:40]), (None, "illegal memory access")))

_k1 = load("inference_speed_mm_kernel_v1.json")
_k1_ratio = _k1["batch1_seq64_tf_eager_seconds_per_batch"] / _k1["batch1_seq64_mm_kernel_seconds_per_batch"]
checks.append(("fused kernel v1 correctness/ratio",
               (_k1["mm_params"], _k1["mm_mac_per_token"], _k1["kernel_correctness_max_abs_diff"] < 1e-5,
                abs(_k1["batch1_seq64_speedup_mm_kernel_over_tf_eager"] - _k1_ratio) < 1e-9,
                _k1["batch1_seq64_speedup_mm_kernel_over_tf_eager"] > 1.0) ==
               (296176, 234240, True, True, True),
               (_k1["mm_params"], _k1["mm_mac_per_token"],
                round(_k1["batch1_seq64_speedup_mm_kernel_over_tf_eager"], 3)),
               (296176, 234240, ">1.0")))

_k2 = load("inference_speed_mm_kernel_v2.json")
_k2_ratio1 = _k2["batch1_seq64_tf_eager_seconds_per_batch"] / _k2["batch1_seq64_mm_kernel_seconds_per_batch"]
_k2_ratio32 = _k2["batch32_seq64_tf_eager_seconds_per_batch"] / _k2["batch32_seq64_mm_kernel_seconds_per_batch"]
checks.append(("fused kernel v2 correctness/ratio/target",
               (_k2["mb_kernel_max_abs_diff"] < 1e-5, _k2["sb_kernel_max_abs_diff"] < 1e-5,
                abs(_k2["batch1_seq64_speedup_mm_kernel_over_tf_eager"] - _k2_ratio1) < 1e-9,
                abs(_k2["batch32_seq64_speedup_mm_kernel_over_tf_eager"] - _k2_ratio32) < 1e-9,
                _k2["batch1_seq64_speedup_mm_kernel_over_tf_eager"] > 1.0) ==
               (True, True, True, True, True),
               (round(_k2["mb_kernel_max_abs_diff"], 9), round(_k2["sb_kernel_max_abs_diff"], 9),
                round(_k2["batch1_seq64_speedup_mm_kernel_over_tf_eager"], 3),
                round(_k2["batch32_seq64_speedup_mm_kernel_over_tf_eager"], 3)),
               ("<1e-5", "<1e-5", ">1.0", ">1.0")))

_mm_log15 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 15", "2.4988", "2.3915", "2.3700", "2.2552", "2.3653", "2.2412",
                "2.2930", "2.1795", "3.0010", "2.6932", "fused_mm_inference_v1.py",
                "fused_mm_inference_v2.py", "1.84x", "1.53x", "2.2052", "2.0875",
                "inference_speed_mm_kernel_v1.json", "inference_speed_mm_kernel_v2.json"]:
    checks.append((f"HP_ARCH log Wave15 contains {_needle}", _needle in _mm_log15,
                   _needle in _mm_log15, True))
_mm_readme15 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["2.4988", "2.3700", "2.2930", "2.2052/2.0875", "1.84x", "fused_mm_inference_v1.py"]:
    checks.append((f"README Wave15 contains {_needle}", _needle in _mm_readme15,
                   _needle in _mm_readme15, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _txt = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave15 40k EMA values", "2.2052/2.0875" in _txt and "2.2930/2.1795" in _txt, True, True))

# --- Wave 16: input bottleneck widening ---
_e32 = ["mm_arch_v2_in32_D266.json", "mm_inbot_v3_e32_D266_seed1.json",
        "mm_inbot_v3_e32_D266_seed2.json"]
_e32v = [load(f)["val_bpc"] for f in _e32]
_e32t = [load(f)["test_bpc"] for f in _e32]
checks.append(("input-bottleneck e32_D266 2k 3-seed stats",
               (round(_stats.mean(_e32v), 4), round(_stats.stdev(_e32v), 4),
                round(_stats.mean(_e32t), 4), round(_stats.stdev(_e32t), 4)) ==
               (2.4768, 0.0025, 2.3666, 0.0059),
               (round(_stats.mean(_e32v), 4), round(_stats.stdev(_e32v), 4),
                round(_stats.mean(_e32t), 4), round(_stats.stdev(_e32t), 4)),
               (2.4768, 0.0025, 2.3666, 0.0059)))
_e36 = ["mm_inbot_v2_e36_D265.json", "mm_inbot_v3_e36_D265_seed1.json",
        "mm_inbot_v3_e36_D265_seed2.json"]
_e36v = [load(f)["val_bpc"] for f in _e36]
_e36t = [load(f)["test_bpc"] for f in _e36]
checks.append(("input-bottleneck e36_D265 2k 3-seed stats",
               (round(_stats.mean(_e36v), 4), round(_stats.stdev(_e36v), 4),
                round(_stats.mean(_e36t), 4), round(_stats.stdev(_e36t), 4)) ==
               (2.4770, 0.0042, 2.3678, 0.0036),
               (round(_stats.mean(_e36v), 4), round(_stats.stdev(_e36v), 4),
                round(_stats.mean(_e36t), 4), round(_stats.stdev(_e36t), 4)),
               (2.4770, 0.0042, 2.3678, 0.0036)))
_w16 = {
    "mm_inbot_v1_in16_D270.json": (2.4866, 2.3759),
    "mm_inbot_v1_in24_D268.json": (2.4832, 2.3716),
    "mm_inbot_v1_in8_D272.json": (2.5078, 2.3946),
    "mm_inbot_v1_in16_eh32_D300.json": (2.4921, 2.3855),
    "mm_inbot_v1_in16_eh64_D290.json": (2.4868, 2.3757),
    "mm_inbot_v1_in32_eh64_D286.json": (2.4855, 2.3806),
    "mm_inbot_v1_in4_D273.json": (2.5610, 2.4407),
    "mm_inbot_v1_K4_M3_D253_in16_eh64.json": (2.5272, 2.4306),
    "mm_inbot_v1_K3_M2_D291_in16_eh64.json": (2.5140, 2.3958),
    "mm_inbot_v2_e28_D267.json": (2.4827, 2.3791),
    "mm_inbot_v2_e30_D266.json": (2.4841, 2.3784),
    "mm_inbot_v2_e34_D265.json": (2.4884, 2.3769),
    "mm_inbot_v2_e40_D264.json": (2.4815, 2.3703),
    "mm_inbot_v2_e44_D263.json": (2.4811, 2.3735),
    "mm_inbot_v2_e48_D261.json": (2.4852, 2.3773),
    "mm_inbot_long_v1_e32_D266_ema0.99_5k.json": (2.3403, 2.2290),
    "mm_inbot_long_v1_e32_D266_ema0.99_10k.json": (2.2714, 2.1590),
    "mm_arch_v2_in64_D257.json": (2.4932, 2.3805),
    "mm_arch_v2_in96_D248.json": (2.4983, 2.3907),
    "mm_arch_v3_resmix0.05.json": (2.5019, 2.3948),
    "mm_arch_v3_resmix0.1.json": (2.5107, 2.4008),
    "mm_arch_v3_resmix0.25.json": (2.5035, 2.3928),
    "mm_inbot_long_v2_e32_D266_ema0.99_40k.json": (2.1803, 2.0484),
}
_w16_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
            for f, exp in _w16.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("Wave 16 input-bottleneck values", not _w16_bad, _w16_bad, []))
_e32j = load("mm_arch_v2_in32_D266.json")
checks.append(("e32_D266 params/MAC/within",
               (_e32j["params"], _e32j["mac_per_token_approx"],
                bool(_e32j["within_target_params"] and _e32j["within_target_mac"])) ==
               (297590, 288876, True),
               (_e32j["params"], _e32j["mac_per_token_approx"]), (297590, 288876)))
_mm_log16 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 16", "e_in=32", "2.4768", "2.3666", "2.3403", "2.2290",
                "2.2714", "2.1590", "297,590", "288,876", "2.5610",
                "2.1803", "2.0484", "Wave 17", "1.985x", "inference_speed_compare_v1.json"]:
    checks.append((f"HP_ARCH log Wave16 contains {_needle}", _needle in _mm_log16,
                   _needle in _mm_log16, True))
_mm_readme16 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["input-bottleneck", "2.4768", "2.3666", "2.3403/2.2290", "2.2714/2.1590",
                "297,590", "288,876", "2.1803/2.0484", "1.985x"]:
    checks.append((f"README Wave16 contains {_needle}", _needle in _mm_readme16,
                   _needle in _mm_readme16, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _txt = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave16/17 40k + speed values",
                   "2.1803/2.0484" in _txt and "1.985x" in _txt, True, True))

_sc = load("inference_speed_compare_v1.json")
_b1 = _sc["batch1_seq64"]
_b32 = _sc["batch32_seq64"]
_v1m = _b1["mm_v1_sb_kernel"]
_v2m = _b1["mm_v2_mb_kernel"]
_tfm = _b1["tf_eager"]
checks.append(("speed compare kernels correct + target not met",
               (_sc["mm_params"], _sc["mm_mac_per_token"], _sc["tf_params"]) == (296176, 234240, 2983680)
               and all(v < 1e-5 for v in _sc["kernel_max_abs_diff"].values())
               and abs(_v1m["speedup_vs_tf_eager_min"] - _tfm["min_seconds"] / _v1m["min_seconds"]) < 1e-9
               and abs(_v2m["speedup_vs_tf_eager_min"] - _tfm["min_seconds"] / _v2m["min_seconds"]) < 1e-9
               and _v1m["min_seconds"] < _tfm["min_seconds"]
               and round(_v1m["speedup_vs_tf_eager_min"], 3) == 1.985
               and round(_v2m["speedup_vs_tf_eager_min"], 3) == 1.903
               and _v1m["speedup_vs_tf_eager_min"] < 3.0,
               (_sc["kernel_max_abs_diff"], round(_v1m["speedup_vs_tf_eager_min"], 3),
                round(_v2m["speedup_vs_tf_eager_min"], 3)),
               ("<1e-5", 1.985, 1.903)))
checks.append(("speed compare batch32 v1 min > tf favorable",
               round(_b32["mm_v1_sb_kernel"]["speedup_vs_tf_eager_min"], 3) == 1.198
               and round(_b32["mm_v1_sb_kernel"]["speedup_vs_tf_eager_median"], 3) == 1.666,
               (round(_b32["mm_v1_sb_kernel"]["speedup_vs_tf_eager_min"], 3),
                round(_b32["mm_v1_sb_kernel"]["speedup_vs_tf_eager_median"], 3)),
               (1.198, 1.666)))

# --- Wave 18: retune on input-bottleneck winner e32 D266 (all null/negative vs baseline) ---
_w18 = {
    "mm_inbot_lr_v1_lr2e-3.json": (2.4912, 2.3784),
    "mm_inbot_lr_v1_lr2.5e-3.json": (2.4830, 2.3744),
    "mm_inbot_lr_v1_lr3.5e-3.json": (2.4812, 2.3627),
    "mm_inbot_lr_v1_lr4e-3.json": (2.4820, 2.3676),
    "mm_inbot_lr_v1_wd0.01.json": (2.4751, 2.3608),
    "mm_inbot_lr_v1_lrmin1.5e-4.json": (2.4792, 2.3674),
    "mm_inbot_arch_v1_z_bias.json": (2.4807, 2.3698),
    "mm_inbot_arch_v1_post_bias.json": (2.4797, 2.3683),
    "mm_inbot_arch_v1_step_gamma.json": (2.4787, 2.3706),
    "mm_inbot_arch_v1_gauss_init.json": (2.4884, 2.3752),
    "mm_inbot_arch_v1_ema0.995.json": (2.4783, 2.3656),
    "mm_inbot_arch_v1_ema0.98.json": (2.4756, 2.3622),
    "mm_inbot_arch_v1_clip2.json": (2.4779, 2.3714),
    "mm_inbot_gate_v1_gate_h_0.95.json": (2.4854, 2.3704),
    "mm_inbot_gate_v1_gate_a_0.95.json": (2.4826, 2.3691),
    "mm_inbot_gate_v1_gate_static_0.95.json": (2.4864, 2.3680),
    "mm_inbot_gate_v1_gate_h_0.5.json": (2.5175, 2.4142),
    "mm_inbot_gate_v1_gate_a_0.5.json": (2.5139, 2.4122),
    "mm_inbot_gate_v1_gate_static_0.5.json": (2.5238, 2.4182),
}
_w18_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
            for f, exp in _w18.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("Wave 18 retune/gate sweep values", not _w18_bad, _w18_bad, []))
_base = load("mm_arch_v2_in32_D266.json")
checks.append(("Wave 18 baseline still best among retunes",
               all(round(load(f)["val_bpc"], 4) >= round(_base["val_bpc"], 4) - 1e-9 for f in _w18),
               (round(_base["val_bpc"], 4), min(round(load(f)["val_bpc"], 4) for f in _w18)),
               (2.4750, ">=2.4750")))
_log18 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 18", "2.4912", "2.5238", "Kronecker Embeddings", "StateHead",
                "Gated carry", "2.2214", "2.1012"]:
    checks.append((f"HP_ARCH log Wave18 contains {_needle}", _needle in _log18, _needle in _log18, True))
_j20 = load("mm_inbot_long_v3_e32_D266_ema0.99_20k.json")
checks.append(("input-bottleneck e32 20k EMA values/budget",
               (round(_j20["val_bpc"], 4), round(_j20["test_bpc"], 4), _j20["params"],
                _j20["mac_per_token_approx"], _j20["steps"]) == (2.2214, 2.1012, 297590, 288876, 20000),
               (round(_j20["val_bpc"], 4), round(_j20["test_bpc"], 4), _j20["params"], _j20["steps"]),
               (2.2214, 2.1012, 297590, 20000)))
for _fn in ("README.md", "EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _txt18 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave18 20k values", "2.2214" in _txt18 and "2.1012" in _txt18, True, True))

# --- Wave 19: context-length extrapolation + low-data efficiency ---
_cx = load("inference_context_extrapolation_v1.json")
_cx_exp = {"16": (2.5018, 2.3144), "32": (2.3960, 2.1734), "64": (2.2714, 2.1590),
           "128": (2.2632, 2.0983), "256": (2.2321, 2.1015), "512": (2.2123, 2.0602)}
_cx_bad = [(k, round(v["val_bpc"], 4), round(v["test_bpc"], 4))
           for k, v in _cx["context_eval"].items()
           if (round(v["val_bpc"], 4), round(v["test_bpc"], 4)) != _cx_exp[k]]
checks.append(("context extrapolation seq16..512 values", not _cx_bad, _cx_bad, []))
checks.append(("context extrapolation config + TF failure",
               (_cx["trained_seq"], _cx["train_steps"], _cx["params"],
                _cx["mac_per_token_approx"], _cx["fixed_state_floats"]) == (64, 10000, 297590, 288876, 266)
               and "device-side assert" in (_cx["tf_ctx64_seq128_error"] or ""),
               (_cx["trained_seq"], _cx["params"], (_cx["tf_ctx64_seq128_error"] or "")[:45]),
               (64, 297590, "device-side assert")))
_cf = load("context_extrapolation_fair_v1.json")
_cw = _cf["windows"]
checks.append(("matched-window context tail gain",
               (_cf["trained_seq"], _cf["eval_seq"], _cf["state_floats"]) == (64, 512, 266)
               and _cw["val"]["tail_tokens"] == 114688
               and round(_cw["val"]["continuous_val_bpc"], 4) == 2.2390
               and round(_cw["val"]["reset64_val_bpc"], 4) == 2.3052
               and round(_cw["val"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0662
               and round(_cw["test"]["continuous_val_bpc"], 4) == 2.1040
               and round(_cw["test"]["reset64_val_bpc"], 4) == 2.1758
               and round(_cw["test"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0717
               and _cw["val"]["first64_max_abs_logit_diff"] == 0.0
               and _cw["test"]["first64_max_abs_logit_diff"] == 0.0,
               (round(_cw["val"]["delta_continuous_minus_reset64_bpc"], 4),
                round(_cw["test"]["delta_continuous_minus_reset64_bpc"], 4)),
               (-0.0662, -0.0717)))
_dmm = load("data_eff_v1_mm_sub1000000_st5000_s0.json")
_dtf = load("data_eff_v1_tf_sub1000000_st5000_s0.json")
checks.append(("low-data 1MB 5k ours vs TF",
               (round(_dmm["val_bpc"], 4), round(_dmm["test_bpc"], 4),
                round(_dtf["val_bpc"], 4), round(_dtf["test_bpc"], 4),
                _dmm["params"], _dtf["params"], _dmm["mac_per_token_approx"],
                _dtf["mac_per_token_approx"], _dmm["subset_bytes"],
                _dmm["steps"], _dtf["steps"]) ==
               (2.5098, 2.3860, 2.5780, 2.4552, 297590, 2983680, 288876, 2949120,
                1000000, 5000, 5000)
               and round(_dmm["val_bpc"] - _dtf["val_bpc"], 4) == -0.0682
               and round(_dmm["test_bpc"] - _dtf["test_bpc"], 4) == -0.0692,
               (round(_dmm["val_bpc"] - _dtf["val_bpc"], 4),
                round(_dmm["test_bpc"] - _dtf["test_bpc"], 4)),
               (-0.0682, -0.0692)))
_log19 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 19", "2.2123", "2.0602", "-0.0662", "-0.0717", "2.5098", "2.3860",
                "2.5780", "2.4552"]:
    checks.append((f"HP_ARCH log Wave19 contains {_needle}", _needle in _log19, _needle in _log19, True))
_readme19 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Context-length extrapolation", "2.2123/2.0602", "-0.0662", "-0.0717",
                "2.5098/2.3860", "2.5780/2.4552"]:
    checks.append((f"README Wave19 contains {_needle}", _needle in _readme19, _needle in _readme19, True))

# --- Wave 20: feedback width / inner injection / seq-length training (all negative) ---
_w20 = {
    "mm_inbot_fb_v1_fb2.json": (2.4831, 2.3675),
    "mm_inbot_fb_v1_fb4.json": (2.4894, 2.3750),
    "mm_inbot_fb_v1_fb8.json": (2.4789, 2.3740),
    "mm_inbot_fb_v1_fb16.json": (2.4780, 2.3724),
    "mm_inbot_fb_v1_inject_each.json": (2.4968, 2.3907),
    "mm_inbot_fb_v1_fb4_inject_each.json": (2.4928, 2.3860),
}
_w20_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
            for f, exp in _w20.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp
            or load(f)["params"] != 297590 or load(f)["mac_per_token_approx"] != 288876]
checks.append(("Wave 20 feedback/injection values + budget", not _w20_bad, _w20_bad, []))
_sl = load("mm_inbot_seqlength_v1.json")
_sl_exp = {
    "seq64_10k": {"64": (2.2867, 2.1260), "128": (2.2753, 2.0961), "256": (2.2279, 2.1291)},
    "seq128_5k": {"64": (2.3067, 2.1499), "128": (2.2899, 2.1120), "256": (2.2344, 2.1393)},
}
_sl_bad = [(mn, seq, round(v["val_bpc"], 4), round(v["test_bpc"], 4))
           for mn, d in _sl["results"].items() for seq, v in d.items()
           if (round(v["val_bpc"], 4), round(v["test_bpc"], 4)) != _sl_exp[mn][seq]]
checks.append(("Wave 20 seq-length training values",
               not _sl_bad and _sl["params"] == 297590 and _sl["mac_per_token"] == 288876
               and _sl["train_tokens"] == 10240000,
               _sl_bad, []))
_log20 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 20", "fb_k=16", "2.4780", "2.4968", "seq128 (5k steps)", "2.3067", "2.1499"]:
    checks.append((f"HP_ARCH log Wave20 contains {_needle}", _needle in _log20, _needle in _log20, True))
_readme20 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 20", "2.4780", "2.4968", "seq=128", "2.3067/2.1499"]:
    checks.append((f"README Wave20 contains {_needle}", _needle in _readme20, _needle in _readme20, True))

# --- Wave 21: readout token-embedding shortcut (all negative) ---
_w21 = {
    "mm_inbot_readskip_v1_skip0.25.json": (2.4780, 2.3650, 297590),
    "mm_inbot_readskip_v1_skip0.5.json": (2.4903, 2.3772, 297590),
    "mm_inbot_readskip_v1_skip1.0.json": (2.4953, 2.3879, 297590),
    "mm_inbot_readskip_v1_skip2.0.json": (2.5126, 2.3969, 297590),
    "mm_inbot_readskip_v1_learn0.json": (2.4785, 2.3635, 297591),
    "mm_inbot_readskip_v1_learn1.json": (2.4963, 2.3862, 297591),
}
_w21_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4), load(f)["params"])
            for f, exp in _w21.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4), load(f)["params"]) != exp]
checks.append(("Wave 21 readout-skip values/params", not _w21_bad, _w21_bad, []))
checks.append(("Wave 21 learned lambdas recorded",
               round(load("mm_inbot_readskip_v1_learn0.json")["learned_readout_skip"], 4) == -0.0611
               and round(load("mm_inbot_readskip_v1_learn1.json")["learned_readout_skip"], 4) == 0.4310,
               (round(load("mm_inbot_readskip_v1_learn0.json")["learned_readout_skip"], 4),
                round(load("mm_inbot_readskip_v1_learn1.json")["learned_readout_skip"], 4)),
               (-0.0611, 0.4310)))
_log21 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 21", "2.4780", "2.5126", "0.4310", "readout token-embedding shortcut"]:
    checks.append((f"HP_ARCH log Wave21 contains {_needle}", _needle in _log21, _needle in _log21, True))
_readme21 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 20/21", "readout token-embedding shortcut", "2.4780-2.5126"]:
    checks.append((f"README Wave21 contains {_needle}", _needle in _readme21, _needle in _readme21, True))

# --- Wave 22: 60k input-bottleneck EMA run ---
_j60 = load("mm_inbot_long_60k_v1_e32_D266_ema0.99_60k.json")
checks.append(("Wave 22 60k EMA values/budget",
               (round(_j60["val_bpc"], 4), round(_j60["test_bpc"], 4), _j60["params"],
                _j60["mac_per_token_approx"], _j60["steps"]) ==
               (2.1595, 2.0436, 297590, 288876, 60000),
               (round(_j60["val_bpc"], 4), round(_j60["test_bpc"], 4),
                _j60["params"], _j60["steps"]),
               (2.1595, 2.0436, 297590, 60000)))
for _fn in ("HP_ARCH_EXPLORATION_LOG.md", "README.md", "EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _txt22 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave22 60k values",
                   ("Wave 22" in _txt22 or _fn != "HP_ARCH_EXPLORATION_LOG.md")
                   and "2.1595" in _txt22 and "2.0436" in _txt22, True, True))

# --- Wave 23: batch training efficiency, 250KB low-data, 60k context extrapolation ---
_w23_b = {
    "mm_inbot_batch_v1_b32_20k.json": (2.1828, 2.0649),
    "mm_inbot_batch_v1_b64_10k.json": (2.1919, 2.0733),
}
_w23b_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
             for f, exp in _w23_b.items()
             if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp
             or load(f)["params"] != 297590 or load(f)["mac_per_token_approx"] != 288876
             or load(f)["tokens_processed"] != 40960000]
checks.append(("Wave 23 batch-size training values", not _w23b_bad, _w23b_bad, []))
_d250m = load("data_eff_v1_mm_sub250000_st5000_s0.json")
_d250t = load("data_eff_v1_tf_sub250000_st5000_s0.json")
checks.append(("Wave 23 250KB low-data ours vs TF",
               (round(_d250m["val_bpc"], 4), round(_d250m["test_bpc"], 4),
                round(_d250t["val_bpc"], 4), round(_d250t["test_bpc"], 4),
                round(_d250m["val_bpc"] - _d250t["val_bpc"], 4),
                round(_d250m["test_bpc"] - _d250t["test_bpc"], 4),
                _d250m["params"], _d250t["params"]) ==
               (3.1181, 2.9860, 3.5875, 3.4363, -0.4694, -0.4503, 297590, 2983680),
               (round(_d250m["val_bpc"], 4), round(_d250t["val_bpc"], 4)),
               (3.1181, 3.5875)))
_c60 = load("context_extrapolation_60k_fair_v1.json")
_c60w = _c60["windows"]
checks.append(("Wave 23 60k context 512/1024 matched windows",
               _c60["train_steps"] == 60000 and _c60["state_floats"] == 266
               and round(_c60w["512"]["val"]["continuous_val_bpc"], 4) == 2.1302
               and round(_c60w["512"]["val"]["reset64_val_bpc"], 4) == 2.2076
               and round(_c60w["512"]["val"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0774
               and round(_c60w["512"]["test"]["continuous_val_bpc"], 4) == 1.9834
               and round(_c60w["512"]["test"]["reset64_val_bpc"], 4) == 2.0638
               and round(_c60w["512"]["test"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0804
               and round(_c60w["1024"]["val"]["continuous_val_bpc"], 4) == 2.1030
               and round(_c60w["1024"]["val"]["reset64_val_bpc"], 4) == 2.1783
               and round(_c60w["1024"]["val"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0753
               and round(_c60w["1024"]["test"]["continuous_val_bpc"], 4) == 2.0092
               and round(_c60w["1024"]["test"]["reset64_val_bpc"], 4) == 2.0907
               and round(_c60w["1024"]["test"]["delta_continuous_minus_reset64_bpc"], 4) == -0.0816
               and _c60w["512"]["val"]["first64_max_abs_logit_diff"] == 0.0
               and _c60w["1024"]["test"]["first64_max_abs_logit_diff"] == 0.0,
               (round(_c60w["512"]["val"]["delta_continuous_minus_reset64_bpc"], 4),
                round(_c60w["1024"]["test"]["delta_continuous_minus_reset64_bpc"], 4)),
               (-0.0774, -0.0816)))
_cs = load("inference_speed_context_scaling_v1.json")
checks.append(("Wave 23 context speed scaling recorded (inconclusive)",
               _cs["mm_params"] == 296176 and _cs["mm_mac_per_token"] == 234240
               and _cs["results"]["64"]["mm_min_s"] > 0
               and _cs["results"]["512"]["tf_min_s"] > 0,
               (round(_cs["results"]["64"]["tf_min_s"] * 1000, 2),
                round(_cs["results"]["512"]["tf_min_s"] * 1000, 2)),
               ("recorded", "recorded")))
_log23 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 23", "3.1181", "3.5875", "-0.4694", "2.1030", "2.0092", "-0.0774", "-0.0816"]:
    checks.append((f"HP_ARCH log Wave23 contains {_needle}", _needle in _log23, _needle in _log23, True))
_readme23 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 23", "3.1181/2.9860", "3.5875/3.4363", "-0.4694", "2.1302", "2.1030", "2.1783"]:
    checks.append((f"README Wave23 contains {_needle}", _needle in _readme23, _needle in _readme23, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave23 values", "3.1181" in _t and "3.5875" in _t and "-0.4694" in _t, True, True))

# --- Wave 24: 60k full context eval + 80k warm-restart continuation ---
_e60 = load("eval_60k_context_full_v1.json")
_e60_exp = {"64": (2.1724, 2.0148), "128": (2.1592, 1.9707), "256": (2.1097, 1.9901),
            "512": (2.0743, 1.9546), "1024": (2.1294, 1.9290)}
_e60_bad = [(k, round(v["val_bpc"], 4), round(v["test_bpc"], 4))
            for k, v in _e60["results"].items()
            if (round(v["val_bpc"], 4), round(v["test_bpc"], 4)) != _e60_exp[k]]
checks.append(("Wave 24 60k full context eval values",
               not _e60_bad and _e60["params"] == 297590 and _e60["mac_per_token"] == 288876,
               _e60_bad, []))
_c80 = load("mm_inbot_continue_80k_v1.json")
checks.append(("Wave 24 80k continuation values/budget",
               (round(_c80["val_bpc"], 4), round(_c80["test_bpc"], 4), _c80["params"],
                _c80["mac_per_token_approx"], _c80["total_steps"], _c80["additional_steps"],
                _c80["continuation_lr"], _c80["continuation_lr_min"]) ==
               (2.1427, 2.0253, 297590, 288876, 80000, 20000, 0.001, 0.0001),
               (round(_c80["val_bpc"], 4), round(_c80["test_bpc"], 4), _c80["total_steps"]),
               (2.1427, 2.0253, 80000)))
_e80 = load("eval_80k_context_full_v1.json")
checks.append(("Wave 24 80k context 512/1024 values",
               (round(_e80["results"]["512"]["val_bpc"], 4),
                round(_e80["results"]["512"]["test_bpc"], 4),
                round(_e80["results"]["1024"]["val_bpc"], 4),
                round(_e80["results"]["1024"]["test_bpc"], 4)) == (2.0588, 1.9370, 2.1146, 1.9092),
               {k: (round(v["val_bpc"], 4), round(v["test_bpc"], 4)) for k, v in _e80["results"].items()},
               {"512": (2.0588, 1.9370), "1024": (2.1146, 1.9092)}))
for _fn in ("HP_ARCH_EXPLORATION_LOG.md", "README.md", "EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t24 = (ROOT / _fn).read_text(encoding="utf-8")
    for _needle in ("2.1427", "2.0253", "2.0588", "1.9370", "2.1146", "1.9092"):
        checks.append((f"{_fn} Wave24 contains {_needle}", _needle in _t24, _needle in _t24, True))

# --- Wave 25: same-budget architecture survey ---
_w25 = {
    "gated_diag_v1_D512_e32_out_norm.json": (2.9288, 2.8590),
    "gated_diag_v1_D900_e32_noout.json": (3.0138, 2.9487),
    "linear_attn_v1_lin_H8_dk64_dv64_gate_norm.json": (3.1155, 3.0367),
    "tf_small_budget_v1_tf_d112_L2_ff224.json": (3.0102, 2.9390),
    "tf_small_budget_v1_tf_d128_L1_ff256.json": (3.0904, 3.0270),
    "tf_small_budget_v1_tf_d128_L1_ff320.json": (3.0691, 3.0070),
    "tf_small_budget_v1_tf_d96_L2_ff192.json": (3.0906, 3.0297),
    "rnn_budget_v1_gru_D256_e32.json": (2.7333, 2.6501),
    "rnn_budget_v1_gru_D240_e32.json": (2.7447, 2.6674),
    "rnn_budget_v1_lstm_D216_e32.json": (2.9067, 2.8406),
    "rnn_budget_v1_lstm_D224_e32.json": (2.8751, 2.7976),
    "rnn_budget_v1_gru2_D160_e32.json": (2.7173, 2.6341),
    "rnn_budget_v1_lstm2_D136_e32.json": (3.0527, 2.9809),
    "rnn_budget_v1_gru3_D120_e32.json": (2.8634, 2.7964),
    "rnn_budget_v1_lstm3_D104_e32.json": (3.5381, 3.5098),
}
_w25_bad = [(f, round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4))
            for f, exp in _w25.items()
            if (round(load(f)["val_bpc"], 4), round(load(f)["test_bpc"], 4)) != exp]
checks.append(("Wave 25 architecture survey values", not _w25_bad, _w25_bad, []))
_ld = load("linear_attn_v1_lin_H4_dk96_dv96_delta_gate_norm.json")
checks.append(("Wave 25 delta-rule NaN preserved",
               (not math.isfinite(_ld["val_bpc"]) and not math.isfinite(_ld["test_bpc"])
                and _ld["params"] == 156680 and _ld["mac_per_token_approx"] == 258048) is True,
               (_ld["val_bpc"], _ld["test_bpc"], _ld["params"]), ("NaN", "NaN", 156680)))
_base25 = load("mm_arch_v2_in32_D266.json")
checks.append(("Wave 25 dense multi-matrix dominates all other families",
               all(load(f)["val_bpc"] > _base25["val_bpc"] for f in _w25),
               (round(_base25["val_bpc"], 4), round(min(load(f)["val_bpc"] for f in _w25), 4)),
               (2.4750, "all > 2.4750")))
_log25 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 25", "2.7173", "3.0102", "2.9288", "3.1155", "NaN"]:
    checks.append((f"HP_ARCH log Wave25 contains {_needle}", _needle in _log25, _needle in _log25, True))
_readme25 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 25", "2.7173/2.6341", "3.0102/2.9390", "2.9288-3.0138", "3.1155/3.0367"]:
    checks.append((f"README Wave25 contains {_needle}", _needle in _readme25, _needle in _readme25, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t25 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave25 values", "2.7173" in _t25 and "3.0102" in _t25 and "3.1155" in _t25, True, True))

# --- Wave 26: resnorm negatives, low-rank negatives, frontier sweep, K2 new best ---
_base26 = load("mm_arch_v2_in32_D266.json")
_rs_exp = {
    "preact0.25": (2.4817, 2.3747), "preact0.5": (2.4854, 2.3758),
    "preact1.0": (2.5012, 2.3890), "norm_pre": (2.5155, 2.4046),
    "norm_pre_res0.5": (2.5277, 2.4212), "norm_pre_res1.0": (2.5517, 2.4496),
}
_rs_bad = [(k, round(load(f"mm_inbot_resnorm_v1_{k}.json")["val_bpc"], 4),
            round(load(f"mm_inbot_resnorm_v1_{k}.json")["test_bpc"], 4))
           for k, exp in _rs_exp.items()
           if (round(load(f"mm_inbot_resnorm_v1_{k}.json")["val_bpc"], 4),
               round(load(f"mm_inbot_resnorm_v1_{k}.json")["test_bpc"], 4)) != exp]
checks.append(("Wave 26 resnorm sweep values", not _rs_bad, _rs_bad, []))
checks.append(("Wave 26 resnorm all worse than base",
               all(load(f"mm_inbot_resnorm_v1_{k}.json")["val_bpc"] > _base26["val_bpc"]
                   and load(f"mm_inbot_resnorm_v1_{k}.json")["test_bpc"] > _base26["test_bpc"]
                   for k in _rs_exp), True, True))

_lr_exp = {
    "D384_r64_M3_in3": (2.6811, 2.6005, 266880, 258048),
    "D384_r76_M3_in3": (2.6556, 2.5606, 294528, 285696),
    "D384_r64_M2_in3": (2.6734, 2.5869, 217728, 258048),
    "D432_r60_M3_in3": (2.6675, 2.5757, 288816, 279936),
    "D448_r59_M3_in3": (2.6762, 2.5855, 296512, 287616),
    "D512_r44_M3_in3": (2.7314, 2.6504, 291584, 282624),
    "D360_r64_M2_in4": (2.7690, 2.6975, 204648, 288000),
    "D320_r64_M4_in4": (2.7262, 2.6476, 264768, 256000),
}
_lr_bad = []
for k, exp in _lr_exp.items():
    j = load(f"lowrank_mm_v1_{k}.json")
    if (round(j["val_bpc"], 4), round(j["test_bpc"], 4), j["params"],
            j["mac_per_token_approx"]) != exp:
        _lr_bad.append(k)
checks.append(("Wave 26 low-rank sweep values", not _lr_bad, _lr_bad, []))
checks.append(("Wave 26 low-rank all worse than dense base",
               all(load(f"lowrank_mm_v1_{k}.json")["val_bpc"] > _base26["val_bpc"]
                   for k in _lr_exp), True, True))

_fr_exp = {
    "K1_M1_D412": (2.5488, 2.4445, 297260, 288400),
    "K2_M2_D315": (2.4531, 2.3535, 297933, 289170),
    "K3_M3_D266": (2.4750, 2.3615, 297590, 288876),
    "K4_M4_D235": (2.5101, 2.4034, 297263, 288580),
    "K5_M5_D213": (2.5625, 2.4520, 296850, 288189),
    "K6_M6_D197": (2.6103, 2.5121, 298235, 289590),
    "K7_M7_D183": (2.6420, 2.5449, 295758, 287127),
}
_fr_bad = []
for k, exp in _fr_exp.items():
    j = load(f"mm_frontier_v1_{k}.json")
    if (round(j["val_bpc"], 4), round(j["test_bpc"], 4), j["params"],
            j["mac_per_token_approx"]) != exp:
        _fr_bad.append(k)
checks.append(("Wave 26 frontier sweep values", not _fr_bad, _fr_bad, []))
_k2_rows = [load("mm_frontier_v1_K2_M2_D315.json")] + [
    load(f"mm_k2_validate_v1_D315_M2_I2_e32_s{s}.json") for s in (1, 2)]
_k2_vals = [r["val_bpc"] for r in _k2_rows]
_k2_tests = [r["test_bpc"] for r in _k2_rows]
_k2_vmean, _k2_vsd = statistics.mean(_k2_vals), statistics.stdev(_k2_vals)
_k2_tmean, _k2_tsd = statistics.mean(_k2_tests), statistics.stdev(_k2_tests)
checks.append(("Wave 26 K2_M2_D315 3-seed validation stats",
               (round(_k2_vmean, 4), round(_k2_vsd, 4), round(_k2_tmean, 4),
                round(_k2_tsd, 4)) == (2.4582, 0.0044, 2.3563, 0.0040),
               (round(_k2_vmean, 4), round(_k2_vsd, 4), round(_k2_tmean, 4),
                round(_k2_tsd, 4)),
               (2.4582, 0.0044, 2.3563, 0.0040)))
checks.append(("Wave 26 K2 beats K3 3-seed mean",
               _k2_vmean < 2.4768 - 0.01 and _k2_tmean < 2.3666 - 0.005
               and all(r["params"] == 297933 and r["mac_per_token_approx"] == 289170
                       for r in _k2_rows),
               (round(_k2_vmean, 4), round(_k2_tmean, 4)),
               ("<2.4668", "<2.3616")))
checks.append(("Wave 26 K2 is frontier val minimum",
               all(load(f"mm_frontier_v1_{k}.json")["val_bpc"] > _k2_rows[0]["val_bpc"]
                   for k in _fr_exp if k != "K2_M2_D315"), True, True))
_k2_extra = {
    "D318_M2_I2_e24_s0": (2.4770, 2.3619, 298006, 291288),
    "D321_M2_I2_e16_s0": (2.4776, 2.3724, 298067, 293394),
    "D323_M2_I2_e8_s0": (2.4981, 2.3928, 296557, 293930),
}
_k2_x_bad = []
for k, exp in _k2_extra.items():
    j = load(f"mm_k2_validate_v1_{k}.json")
    if (round(j["val_bpc"], 4), round(j["test_bpc"], 4), j["params"],
            j["mac_per_token_approx"]) != exp:
        _k2_x_bad.append(k)
checks.append(("Wave 26 K2 e_in/D tradeoff values", not _k2_x_bad, _k2_x_bad, []))
checks.append(("Wave 26 K2 e_in tradeoff all worse than e32 D315",
               all(load(f"mm_k2_validate_v1_{k}.json")["val_bpc"]
                   > _k2_rows[0]["val_bpc"] for k in _k2_extra), True, True))
_k2_10k = load("mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json")
checks.append(("Wave 26 K2 10k values/budget/beats K3 10k",
               (round(_k2_10k["val_bpc"], 4), round(_k2_10k["test_bpc"], 4),
                _k2_10k["params"], _k2_10k["mac_per_token_approx"], _k2_10k["steps"])
               == (2.2597, 2.1532, 297933, 289170, 10000)
               and _k2_10k["val_bpc"] < 2.2714 and _k2_10k["test_bpc"] < 2.1590,
               (round(_k2_10k["val_bpc"], 4), round(_k2_10k["test_bpc"], 4)),
               (2.2597, 2.1532)))
_log26 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 26", "Wave 27", "2.4582", "2.3563", "2.4531", "2.6556",
                "2.5488", "2.6420", "2.2597", "2.4981", "NOT ACHIEVED",
                "3× 速度目標は NOT ACHIEVED"]:
    checks.append((f"HP_ARCH log Wave26/27 contains {_needle}", _needle in _log26, _needle in _log26, True))

# --- Wave 27: fused inference kernels v5/v6/v7 (3x NOT achieved) ---
_s5 = load("inference_speed_mm_kernel_v5.json")
_s6 = load("inference_speed_mm_kernel_v6.json")
_s7 = load("inference_speed_mm_kernel_v7.json")
checks.append(("Wave 27 kernel JSON studies/models",
               _s5["study"] == "inference_speed_mm_kernel_v5"
               and _s6["study"] == "inference_speed_mm_kernel_v6"
               and _s7["study"] == "inference_speed_mm_kernel_v7"
               and set(_s6["models"]) == {"K1_M1_D412", "K2_M2_D315", "K3_M3_D266"}
               and set(_s7["models"]) == {"K1_M1_D412", "K2_M2_D315", "K3_M3_D266"},
               (list(_s6["models"]), list(_s7["models"])), "3 models each"))
_diff_bad = []
for _s, _tag in ((_s6, "v6"), (_s7, "v7")):
    for _mn, _mr in _s["models"].items():
        for _k, _v in _mr["kernel_max_abs_diff"].items():
            if not (_v < 2e-6):
                _diff_bad.append((_tag, _mn, _k, _v))
checks.append(("Wave 27 v6/v7 kernel correctness < 2e-6", not _diff_bad, _diff_bad[:3], []))
_ratio_bad = []
_max_min = 0.0
_max_med = 0.0
for _s in (_s5, _s6, _s7):
    for _mn, _mr in _s["models"].items():
        _b1 = _mr["batch1_seq64"]
        _tf_min = _b1["tf_eager"]["min_seconds"]
        _tf_med = _b1["tf_eager"]["median_seconds"]
        for _name, _st in _b1.items():
            r_min = _tf_min / _st["min_seconds"]
            r_med = _tf_med / _st["median_seconds"]
            if abs(r_min - _st["speedup_vs_tf_eager_min"]) > 1e-6 or \
               abs(r_med - _st["speedup_vs_tf_eager_median"]) > 1e-6:
                _ratio_bad.append((_mn, _name))
            if _name.startswith("mm_v"):
                _max_min = max(_max_min, r_min)
                _max_med = max(_max_med, r_med)
checks.append(("Wave 27 kernel speedup ratios consistent", not _ratio_bad, _ratio_bad[:3], []))
checks.append(("Wave 27 3x target not achieved (max measured < 3x)",
               _max_min < 3.0 and _max_med < 3.0 and _max_med > 2.0,
               (round(_max_min, 3), round(_max_med, 3)), "< 3.0"))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t26 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave26/27 values",
                   "2.4531" in _t26 and "2.4582" in _t26 and "2.6556" in _t26
                   and "2.5488" in _t26 and "1.55" in _t26, True, True))
_readme26 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 26", "Wave 27", "2.4582", "2.3563", "2.4531", "2.6556",
                "2.5488", "2.2597", "2.4981", "NOT ACHIEVED"]:
    checks.append((f"README Wave26/27 contains {_needle}", _needle in _readme26, _needle in _readme26, True))

# --- Wave 28: scaling measurements (width / topology / tokens / context / TF ref) ---
_w28_exp = {
    64: (35136, 26624, 3.1073, 3.0388),
    128: (78208, 69632, 2.7846, 2.7015),
    192: (137664, 129024, 2.6099, 2.5105),
    256: (213504, 204800, 2.5238, 2.4251),
    315: (297933, 289170, 2.4531, 2.3535),
    384: (414336, 405504, 2.4266, 2.3204),
    480: (607968, 599040, 2.3954, 2.2813),
    640: (1012608, 1003520, 2.3590, 2.2532),
}
_w28_files = {}
_w28_bad = []
for D, exp in _w28_exp.items():
    fn = "mm_frontier_v1_K2_M2_D315.json" if D == 315 else f"scaling_width_v1_D{D}.json"
    _w28_files[D] = fn
    j = load(fn)
    got = (j["params"], j["mac_per_token_approx"], round(j["val_bpc"], 4),
           round(j["test_bpc"], 4))
    if got != exp:
        _w28_bad.append((D, got))
checks.append(("Wave 28 width scaling values", not _w28_bad, _w28_bad, []))
_w28_pts = [load(_w28_files[D]) for D in sorted(_w28_exp)]
checks.append(("Wave 28 width monotonic improvement with D",
               all(_w28_pts[i]["val_bpc"] > _w28_pts[i + 1]["val_bpc"]
                   and _w28_pts[i]["test_bpc"] > _w28_pts[i + 1]["test_bpc"]
                   for i in range(len(_w28_pts) - 1)), True, True))
_s28 = load("scaling_v1_summary.json")
_wf = _s28["width"]["fit_val_vs_log10_mac"]
_wsub = _s28["width"]["fit_within_budget_val_vs_log10_mac"]
checks.append(("Wave 28 width power-law fits",
               (round(_wf["slope"], 3), round(_wf["r2"], 3),
                round(_wsub["slope"], 3), round(_wsub["r2"], 3)) == (-0.472, 0.922, -0.633, 0.986),
               (round(_wf["slope"], 3), round(_wf["r2"], 3),
                round(_wsub["slope"], 3), round(_wsub["r2"], 3)),
               (-0.472, 0.922, -0.633, 0.986)))
_tf_exp = {
    48: (65920, 61440, 3.5455, 3.5117),
    64: (104192, 98304, 3.3066, 3.2504),
    96: (205312, 196608, 3.0906, 3.0297),
    128: (339200, 327680, 2.9356, 2.8700),
    192: (705280, 688128, 2.7991, 2.7157),
    256: (1202432, 1179648, 2.7132, 2.6291),
    384: (2589952, 2555904, 2.6475, 2.5597),
}
_tf_bad = []
for d, exp in _tf_exp.items():
    j = load(f"scaling_tf_v1_d{d}.json")
    got = (j["params"], j["mac_per_token_approx"], round(j["val_bpc"], 4),
           round(j["test_bpc"], 4))
    if got != exp:
        _tf_bad.append((d, got))
checks.append(("Wave 28 TF reference scaling values", not _tf_bad, _tf_bad, []))
_tff = _s28["tf_width"]["fit_val_vs_log10_mac"]
checks.append(("Wave 28 TF scaling fit",
               (round(_tff["slope"], 3), round(_tff["r2"], 3)) == (-0.546, 0.937),
               (round(_tff["slope"], 3), round(_tff["r2"], 3)), (-0.546, 0.937)))
_topo_exp = {
    ("0.5", "1"): (206, 110418, 101764, 2.7651, 2.6854),
    ("0.5", "2"): (158, 104038, 95432, 2.6869, 2.5904),
    ("0.5", "3"): (133, 99952, 91371, 2.7036, 2.6076),
    ("0.5", "4"): (118, 98246, 89680, 2.7252, 2.6291),
    ("0.75", "1"): (309, 193230, 184473, 2.6329, 2.5402),
    ("0.75", "2"): (236, 188044, 179360, 2.5454, 2.4409),
    ("0.75", "3"): (200, 186248, 177600, 2.5530, 2.4518),
    ("0.75", "4"): (176, 183216, 174592, 2.5872, 2.4782),
    ("1.0", "1"): (412, 297260, 288400, 2.5488, 2.4445),
    ("1.0", "2"): (315, 297933, 289170, 2.4531, 2.3535),
    ("1.0", "3"): (266, 297590, 288876, 2.4750, 2.3615),
    ("1.0", "4"): (235, 297263, 288580, 2.5101, 2.4034),
    ("1.5", "1"): (618, 568974, 559908, 2.4625, 2.3565),
    ("1.5", "2"): (472, 590424, 581504, 2.3920, 2.2798),
    ("1.5", "3"): (399, 601362, 592515, 2.4189, 2.2985),
    ("1.5", "4"): (352, 605792, 596992, 2.4536, 2.3465),
}
_topo_bad = []
_topo_vals = {}
for (s, K), exp in _topo_exp.items():
    if s == "1.0":
        fn = {"1": "mm_frontier_v1_K1_M1_D412.json", "2": "mm_frontier_v1_K2_M2_D315.json",
              "3": "mm_frontier_v1_K3_M3_D266.json", "4": "mm_frontier_v1_K4_M4_D235.json"}[K]
    else:
        fn = f"scaling_topology_v1_s{s}_K{K}_D{exp[0]}.json"
    j = load(fn)
    got = (j["D"], j["params"], j["mac_per_token_approx"], round(j["val_bpc"], 4),
           round(j["test_bpc"], 4))
    _topo_vals[(s, K)] = (j["val_bpc"], j["test_bpc"])
    if got != exp:
        _topo_bad.append(((s, K), got))
checks.append(("Wave 28 topology x budget values", not _topo_bad, _topo_bad, []))
checks.append(("Wave 28 K2 best at every scale",
               all(_topo_vals[(s, "2")][0] < min(_topo_vals[(s, k)][0] for k in ("1", "3", "4"))
                   for s in ("0.5", "0.75", "1.0", "1.5")), True, True))
_tok_exp = {
    1000: (1024000, 2.5958, 2.5001),
    2000: (2048000, 2.4531, 2.3535),
    5000: (5120000, 2.3264, 2.2219),
    10000: (10240000, 2.2597, 2.1532),
    20000: (20480000, 2.2068, 2.0931),
}
_tok_files = {1000: "scaling_tokens_v1_steps1000.json",
              2000: "mm_frontier_v1_K2_M2_D315.json",
              5000: "scaling_tokens_v1_steps5000.json",
              10000: "mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json",
              20000: "scaling_tokens_v1_steps20000.json"}
_tok_bad = []
_tok_pts = []
for st, exp in _tok_exp.items():
    j = load(_tok_files[st])
    _tok_pts.append(j)
    got = (st * 16 * 64, round(j["val_bpc"], 4), round(j["test_bpc"], 4))
    if got != exp or j["params"] != 297933 or j["mac_per_token_approx"] != 289170:
        _tok_bad.append((st, got))
checks.append(("Wave 28 token scaling values", not _tok_bad, _tok_bad, []))
checks.append(("Wave 28 token scaling monotonic",
               all(_tok_pts[i]["val_bpc"] > _tok_pts[i + 1]["val_bpc"]
                   and _tok_pts[i]["test_bpc"] > _tok_pts[i + 1]["test_bpc"]
                   for i in range(len(_tok_pts) - 1)), True, True))
_tkf = _s28["tokens"]["fit_val_vs_log10_tokens"]
_tktf = _s28["tokens"]["fit_test_vs_log10_tokens"]
checks.append(("Wave 28 token scaling fit",
               (round(_tkf["slope"], 3), round(_tkf["r2"], 3),
                round(_tktf["slope"], 3)) == (-0.295, 0.967, -0.308),
               (round(_tkf["slope"], 3), round(_tkf["r2"], 3), round(_tktf["slope"], 3)),
               (-0.295, 0.967, -0.308)))
_c28 = load("eval_k2_10k_context_v1.json")
_ctx_exp = {"64": (2.2757, 2.1237), "128": (2.2640, 2.0912),
            "256": (2.2125, 2.1164), "512": (2.1915, 2.0841),
            "1024": (2.2451, 2.0544)}
_ctx_bad = []
for k, exp in _ctx_exp.items():
    r = _c28["results"][k]
    got = (round(r["val_bpc"], 4), round(r["test_bpc"], 4))
    if got != exp:
        _ctx_bad.append((k, got))
checks.append(("Wave 28 K2 10k context eval values",
               not _ctx_bad and _c28["params"] == 297933
               and _c28["mac_per_token"] == 289170 and _c28["train_steps"] == 10000,
               _ctx_bad, []))
_ch1024 = _c28["results"]["1024"]["test_chunks64_bpc"]
checks.append(("Wave 28 K2 10k seq1024 chunks trend",
               len(_ch1024) == 16 and _ch1024[-1] < _ch1024[0] - 0.15
               and len(_c28["results"]["1024"]["val_chunks64_bpc"]) == 16,
               (round(_ch1024[0], 4), round(_ch1024[-1], 4)), "last << first"))
_cf28 = load("context_extrapolation_k2_10k_fair_v1.json")
_cf_bad = []
for seq, split, exp in (("512", "val", -0.0713), ("512", "test", -0.0719),
                        ("1024", "val", -0.0702), ("1024", "test", -0.0765)):
    r = _cf28["windows"][seq][split]
    if round(r["delta_continuous_minus_reset64_bpc"], 4) != exp or \
       r["first64_max_abs_logit_diff"] != 0.0:
        _cf_bad.append((seq, split, r["delta_continuous_minus_reset64_bpc"],
                        r["first64_max_abs_logit_diff"]))
checks.append(("Wave 28 K2 10k fair context control",
               not _cf_bad and _cf28["params"] == 297933
               and _cf28["mac_per_token"] == 289170 and _cf28["state_floats"] == 315,
               _cf_bad, []))
checks.append(("Wave 28 summary JSON and report exist",
               all(k in _s28 for k in ("width", "tf_width", "topology", "tokens",
                                       "context_k2_10k", "context_k2_10k_fair"))
               and (ROOT / "SCALING_REPORT.md").exists(), True, True))
_log28 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 28", "3.1073", "2.3590", "-0.472", "2.6869", "2.3920",
                "2.5958", "2.2068", "-0.295", "-0.0713"]:
    checks.append((f"HP_ARCH log Wave28 contains {_needle}", _needle in _log28, _needle in _log28, True))
_readme28 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 28", "3.1073", "2.3590", "-0.472", "2.6869", "2.3920",
                "2.5958", "2.2068", "-0.295", "2.2757", "-0.0713"]:
    checks.append((f"README Wave28 contains {_needle}", _needle in _readme28, _needle in _readme28, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t28 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave28 values",
                   "3.1073" in _t28 and "2.3590" in _t28 and "-0.472" in _t28
                   and "2.5958" in _t28 and "-0.0713" in _t28, True, True))
_rep28 = (ROOT / "SCALING_REPORT.md").read_text(encoding="utf-8")
for _needle in ["3.1073", "2.3590", "3.5455", "2.6475", "2.6869", "2.3920",
                "2.5958", "2.2068", "-0.0713", "-0.0765"]:
    checks.append((f"SCALING_REPORT contains {_needle}", _needle in _rep28, _needle in _rep28, True))

# --- Wave 29: extra architecture levers + scaling extras ---
_x28_exp = {
    "tanh_act": (297933, 289170, 2.6158, 2.5340),
    "sym_W": (297933, 289170, 2.5368, 2.4328),
    "skew_W": (297933, 289170, 2.5424, 2.4430),
    "row_norm_W": (297933, 289170, 2.4619, 2.3557),
    "circulant_W": (100113, 289170, 3.0010, 2.9400),
    "learned_fb": (298248, 289800, 2.4557, 2.3551),
    "conv4": (298061, 289266, 2.4575, 2.3558),
    "conv8": (298189, 289394, 2.4566, 2.3563),
    "dense_D305": (282643, 273890, 2.4750, 2.3717),
    "cond_r8_D305": (287587, 283714, 2.4644, 2.3608),
    "cond_r6_D315_e24": (297193, 294258, 2.4716, 2.3552),
}
_x29_bad = []
for k, exp in _x28_exp.items():
    j = load(f"mm_extra_v1_{k}.json")
    got = (j["params"], j["mac_per_token_approx"], round(j["val_bpc"], 4),
           round(j["test_bpc"], 4))
    if got != exp:
        _x29_bad.append((k, got))
checks.append(("Wave 29 extra architecture lever values", not _x29_bad, _x29_bad, []))
checks.append(("Wave 29 all extra levers worse than K2 D315 base",
               all(load(f"mm_extra_v1_{k}.json")["val_bpc"] > 2.4531 for k in _x28_exp), True, True))
checks.append(("Wave 29 input-cond improves its dense D305 baseline",
               load("mm_extra_v1_cond_r8_D305.json")["val_bpc"] < load("mm_extra_v1_dense_D305.json")["val_bpc"]
               and load("mm_extra_v1_cond_r8_D305.json")["test_bpc"] < load("mm_extra_v1_dense_D305.json")["test_bpc"],
               True, True))
_se29_exp = {
    "D640_lr1e-3": (2.3699, 2.2571, 0.001, 2000, 0),
    "D640_lr1p5e-3": (2.3577, 2.2403, 0.0015, 2000, 0),
    "D640_lr2e-3": (2.3507, 2.2337, 0.002, 2000, 0),
    "D640_5k_lr3e-3": (2.2232, 2.1166, 0.003, 5000, 0),
    "D640_s1": (2.3587, 2.2474, 0.003, 2000, 1),
    "D640_s2": (2.3569, 2.2567, 0.003, 2000, 2),
    "D128_s1": (2.7802, 2.6921, 0.003, 2000, 1),
    "D128_s2": (2.7795, 2.6892, 0.003, 2000, 2),
    "K2_I3_D315": (2.4721, 2.3581, 0.003, 2000, 0),
}
_se29_bad = []
for k, exp in _se29_exp.items():
    j = load(f"scaling_extra_v1_{k}.json")
    got = (round(j["val_bpc"], 4), round(j["test_bpc"], 4), j["lr"], j["steps"], j["seed"])
    if got != exp:
        _se29_bad.append((k, got))
checks.append(("Wave 29 scaling extras values", not _se29_bad, _se29_bad, []))
checklist_valid = (
    (round(load("scaling_extra_v1_D640_lr2e-3.json")["val_bpc"], 4), 2.3507)
    and load("scaling_extra_v1_D640_lr2e-3.json")["val_bpc"] < load("scaling_extra_v1_D640_lr1e-3.json")["val_bpc"]
    and load("scaling_extra_v1_D640_lr2e-3.json")["val_bpc"] < load("scaling_width_v1_D640.json")["val_bpc"]
    and load("scaling_extra_v1_D640_5k_lr3e-3.json")["val_bpc"] < load("scaling_width_v1_D640.json")["val_bpc"]
    and load("scaling_extra_v1_K2_I3_D315.json")["mac_per_token_approx"] == 388395
    and load("scaling_extra_v1_K2_I3_D315.json")["val_bpc"] > 2.4531)
checks.append(("Wave 29 scaling extras relations", checklist_valid, True, True))
_d128v = [load(f)["val_bpc"] for f in ("scaling_width_v1_D128.json", "scaling_extra_v1_D128_s1.json", "scaling_extra_v1_D128_s2.json")]
_d128t = [load(f)["test_bpc"] for f in ("scaling_width_v1_D128.json", "scaling_extra_v1_D128_s1.json", "scaling_extra_v1_D128_s2.json")]
_d640v = [load(f)["val_bpc"] for f in ("scaling_width_v1_D640.json", "scaling_extra_v1_D640_s1.json", "scaling_extra_v1_D640_s2.json")]
_d640t = [load(f)["test_bpc"] for f in ("scaling_width_v1_D640.json", "scaling_extra_v1_D640_s1.json", "scaling_extra_v1_D640_s2.json")]
checks.append(("Wave 29 multi-seed endpoint stats",
               (round(statistics.mean(_d128v), 4), round(statistics.stdev(_d128v), 4),
                round(statistics.mean(_d128t), 4), round(statistics.stdev(_d128t), 4))
               == (2.7814, 0.0028, 2.6943, 0.0065)
               and (round(statistics.mean(_d640v), 4), round(statistics.stdev(_d640v), 4),
                    round(statistics.mean(_d640t), 4), round(statistics.stdev(_d640t), 4))
               == (2.3582, 0.0011, 2.2524, 0.0047),
               (round(statistics.mean(_d128v), 4), round(statistics.stdev(_d128v), 4),
                round(statistics.mean(_d640v), 4), round(statistics.stdev(_d640v), 4)),
               (2.7814, 0.0028, 2.3582, 0.0011)))
_tf29_exp = {
    "d96": (205312, 196608, 0.003, 2.8813, 2.8169),
    "d192": (705280, 688128, 0.003, 2.6612, 2.5789),
    "d384": (2589952, 2555904, 0.003, 3.1279, 3.0529),
    "d384_lr0.001": (2589952, 2555904, 0.001, 2.5917, 2.4983),
}
_tf29_bad = []
for k, exp in _tf29_exp.items():
    j = load(f"scaling_tf_tuned_v1_{k}.json")
    got = (j["params"], j["mac_per_token_approx"], j["lr"],
           round(j["val_bpc"], 4), round(j["test_bpc"], 4))
    if got != exp:
        _tf29_bad.append((k, got))
checks.append(("Wave 29 TF tuned schedule values", not _tf29_bad, _tf29_bad, []))

# --- Wave 30: KV decode, speed scaling, streaming, formation, OOD, synthetic copy ---
_kv = load("kv_decode_bench_v1.json")
_kvok = (abs(_kv["speedup_total_min"] - _kv["tf_pipeline_total"]["min_seconds"] /
             _kv["our_pipeline_total"]["min_seconds"]) < 1e-9
         and abs(_kv["speedup_total_median"] - _kv["tf_pipeline_total"]["median_seconds"] /
                 _kv["our_pipeline_total"]["median_seconds"]) < 1e-9
         and abs(_kv["speedup_decode_min"] - _kv["tf_decode_32_steps"]["min_seconds"] /
                 _kv["our_decode_32_steps"]["min_seconds"]) < 1e-9
         and abs(_kv["speedup_decode_median"] - _kv["tf_decode_32_steps"]["median_seconds"] /
                 _kv["our_decode_32_steps"]["median_seconds"]) < 1e-9)
_corr = _kv["correctness"]
checks.append(("Wave 30 KV decode correctness and speedups",
               _kvok and _corr["our_prefill_max_diff"] < 2e-6
               and _corr["our_decode_max_diff"] < 2e-6
               and _corr["tf_prefill_max_diff"] < 2e-4
               and _corr["tf_decode_max_diff"] < 2e-4
               and _kv["speedup_total_median"] > 14.0
               and _kv["speedup_decode_median"] > 23.0
               and _kv["our_params"] == 297933,
               (round(_kv["speedup_total_median"], 2), round(_kv["speedup_decode_median"], 2)),
               (">14", ">23")))
_isp = load("inference_speed_scaling_v1.json")
_ctx_keys = [str(t) for t in (64, 128, 256, 512, 1024)]
_width_ok = ([round(_isp["width_scaling"]["our"][str(D)]["median_seconds"] * 1000, 3)
              for D in (128, 192, 315, 480, 640)] == [0.409, 0.696, 1.504, 3.207, 5.638]
             if set(_isp["width_scaling"]["our"]) == {"128", "192", "315", "480", "640"} else False)
checks.append(("Wave 30 inference speed scaling recorded (negative context/width)",
               all(k in _isp["context_scaling"] for k in _ctx_keys)
               and all(_isp["context_scaling"][k]["speedup_median"] < 1.0 for k in _ctx_keys)
               and _width_ok
               and all(k in _isp["width_scaling"]["tf"] for k in ("96", "192", "384")),
               (round(max(_isp["context_scaling"][k]["speedup_median"] for k in _ctx_keys), 2),
                _width_ok), ("<1", True)))
_st = load("streaming_eval_v1.json")
_st_k2 = _st["models"]["K2_M2_D315_10k"]
_st_k3 = _st["models"]["K3_M3_D266_60k"]
checks.append(("Wave 30 streaming eval values",
               (round(_st_k2["summary"]["continuous_bpc"], 4),
                round(_st_k2["summary"]["reset64_bpc"], 4),
                round(_st_k2["delta_continuous_minus_reset64"], 4))
               == (2.2942, 2.3661, -0.0719)
               and (round(_st_k3["summary"]["continuous_bpc"], 4),
                    round(_st_k3["summary"]["reset64_bpc"], 4),
                    round(_st_k3["delta_continuous_minus_reset64"], 4))
               == (2.1859, 2.2568, -0.0709)
               and _st_k2["forward_stream_check_diff"] == 0.0
               and _st_k3["forward_stream_check_diff"] == 0.0,
               (round(_st_k2["delta_continuous_minus_reset64"], 4),
                round(_st_k3["delta_continuous_minus_reset64"], 4)),
               (-0.0719, -0.0709)))
_fm = load("formation_analysis_v1.json")
_fk2 = _fm["models"]["K2_M2_D315_10k"]
_fk3 = _fm["models"]["K3_M3_D266_60k"]
checks.append(("Wave 30 formation/probing values",
               [round(x, 2) for x in _fk2["weight_stats"]["stable_rank"]] == [18.11, 30.52]
               and [round(x, 2) for x in _fk3["weight_stats"]["stable_rank"]] == [21.66, 20.38, 25.16]
               and round(_fk2["weight_stats"]["pairwise"]["0-1"]["cosine"], 4) == 0.0131
               and round(_fk2["state_stats"]["effective_rank_stable"], 1) == 16.8
               and round(_fk3["state_stats"]["effective_rank_stable"], 1) == 17.8
               and round(_fk2["probes"]["current_token"]["test_acc"], 3) == 0.954
               and round(_fk2["probes"]["previous_token"]["test_acc"], 3) == 0.747
               and round(_fk2["probes"]["token_lag8"]["test_acc"], 3) == 0.113
               and round(_fk2["probes"]["pos_mod16"]["test_acc"], 3) == 0.070
               and round(_fk3["probes"]["current_token"]["test_acc"], 3) == 0.924
               and round(_fk3["probes"]["previous_token"]["test_acc"], 3) == 0.642,
               (round(_fk2["probes"]["current_token"]["test_acc"], 3),
                round(_fk2["probes"]["previous_token"]["test_acc"], 3)),
               (0.954, 0.747)))
_ood = load("ood_eval_code_v1.json")
_ok2 = _ood["models"]["K2_M2_D315_10k"]
_ok3 = _ood["models"]["K3_M3_D266_60k"]
checks.append(("Wave 30 OOD code eval values",
               (round(_ok2["enwik8_test_bpc"], 4), round(_ok2["code_ood_bpc"], 4),
                round(_ok2["ood_gap_bpc"], 4)) == (2.1237, 5.9917, 3.8679)
               and (round(_ok3["enwik8_test_bpc"], 4), round(_ok3["code_ood_bpc"], 4),
                    round(_ok3["ood_gap_bpc"], 4)) == (2.0148, 6.2972, 4.2825),
               (round(_ok2["code_ood_bpc"], 4), round(_ok3["code_ood_bpc"], 4)),
               (5.9917, 6.2972)))
_cp = load("synthetic_copy_v1.json")
checks.append(("Wave 30 synthetic copy 2k values",
               round(_cp["k2_m2_d315"]["copy_accuracy"], 4) == 0.0329
               and round(_cp["tf_d128_L2_ff256"]["copy_accuracy"], 4) == 1.0
               and _cp["k2_m2_d315"]["params"] == 297933
               and _cp["tf_d128_L2_ff256"]["params"] == 339200
               and _cp.get("k2_steps", 2000) == 2000,
               (round(_cp["k2_m2_d315"]["copy_accuracy"], 4),
                round(_cp["tf_d128_L2_ff256"]["copy_accuracy"], 4)), (0.0329, 1.0)))
_cp10 = load("synthetic_copy_v1_k2_10k.json")
checks.append(("Wave 30 synthetic copy K2 10k still chance",
               _cp10["k2_steps"] == 10000
               and round(_cp10["k2_m2_d315"]["copy_accuracy"], 5) == 0.03125
               and round(_cp10["tf_d128_L2_ff256"]["copy_accuracy"], 4) == 1.0,
               (round(_cp10["k2_m2_d315"]["copy_accuracy"], 5), _cp10["k2_steps"]),
               (0.03125, 10000)))
_w2930 = (ROOT / "WAVE29_30_REPORT.md").read_text(encoding="utf-8")
for _needle in ["2.3507", "2.2232", "3.0010", "14.46", "23.40", "5.9917",
                "0.0329", "0.954", "2.2942", "2.3582", "2.7814"]:
    checks.append((f"WAVE29_30_REPORT contains {_needle}", _needle in _w2930, _needle in _w2930, True))
_log29 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 29", "Wave 30", "2.3507", "2.2232", "3.0010", "14.46",
                "23.40", "5.9917", "0.0329", "0.954", "2.2942"]:
    checks.append((f"HP_ARCH log Wave29/30 contains {_needle}", _needle in _log29, _needle in _log29, True))
_readme29 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 29", "Wave 30", "2.3507", "2.2232", "3.0010", "14.46",
                "23.40", "5.9917", "0.0329", "0.954", "2.2942"]:
    checks.append((f"README Wave29/30 contains {_needle}", _needle in _readme29, _needle in _readme29, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t29 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave29/30 values",
                   all(x in _t29 for x in ("2.3507", "2.2232", "3.0010", "14.46",
                                           "23.40", "5.9917", "0.0329", "0.954", "2.2942")),
                   True, True))

# --- Wave 31: hybrid fixed-window attention new best + diagnostics ---
_h31_exp = {
    "dense_D310": (290238, 281480, 2.4757, 2.3643),
    "hybrid_w8": (296734, 288218, 2.4665, 2.3611),
    "hybrid_w16": (296734, 288428, 2.4559, 2.3467),
    "hybrid_w32": (296734, 288752, 2.4490, 2.3437),
    "hybrid_w64": (296734, 289016, 2.4565, 2.3421),
}
_h31_bad = []
for k, exp in _h31_exp.items():
    j = load(f"hybrid_attn_v1_{k}.json")
    got = (j["params"], j["mac_per_token_approx"], round(j["val_bpc"], 4),
           round(j["test_bpc"], 4))
    if got != exp:
        _h31_bad.append((k, got))
checks.append(("Wave 31 hybrid sweep values", not _h31_bad, _h31_bad, []))
_h32s = [load("hybrid_attn_v1_hybrid_w32.json"),
         load("hybrid_attn_v1_w32_s1_2k.json"),
         load("hybrid_attn_v1_w32_s2_2k.json")]
_hv = [j["val_bpc"] for j in _h32s]; _ht = [j["test_bpc"] for j in _h32s]
checks.append(("Wave 31 hybrid_w32 3-seed stats",
               (round(statistics.mean(_hv), 4), round(statistics.stdev(_hv), 4),
                round(statistics.mean(_ht), 4), round(statistics.stdev(_ht), 4))
               == (2.4522, 0.0029, 2.3449, 0.0049)
               and all(j["params"] == 296734 and j["mac_per_token_approx"] == 288752
                       for j in _h32s),
               (round(statistics.mean(_hv), 4), round(statistics.stdev(_hv), 4),
                round(statistics.mean(_ht), 4), round(statistics.stdev(_ht), 4)),
               (2.4522, 0.0029, 2.3449, 0.0049)))
_k2_3v, _k2_3t = 2.4582, 2.3563
checks.append(("Wave 31 hybrid_w32 beats K2 3-seed mean",
               statistics.mean(_hv) < _k2_3v - 0.004
               and statistics.mean(_ht) < _k2_3t - 0.008, True, True))
_h10 = load("hybrid_attn_v1_w32_s0_10k.json")
checks.append(("Wave 31 hybrid_w32 10k values",
               (round(_h10["val_bpc"], 4), round(_h10["test_bpc"], 4),
                _h10["steps"]) == (2.2508, 2.1482, 10000)
               and _h10["val_bpc"] < 2.2597 and _h10["test_bpc"] < 2.1532,
               (round(_h10["val_bpc"], 4), round(_h10["test_bpc"], 4)), (2.2508, 2.1482)))
_hctx = load("eval_hybrid_10k_context_v1.json")
_hctx_exp = {"64": (2.2774, 2.1236), "128": (2.2496, 2.0743),
             "256": (2.1927, 2.0969), "512": (2.1634, 2.0598),
             "1024": (2.2205, 2.0338)}
checks.append(("Wave 31 hybrid 10k context values",
               all((round(_hctx["results"][k]["val_bpc"], 4),
                    round(_hctx["results"][k]["test_bpc"], 4)) == exp
                   for k, exp in _hctx_exp.items())
               and _hctx["params"] == 296734 and _hctx["mac_per_token"] == 288752,
               {k: (round(v["val_bpc"], 4), round(v["test_bpc"], 4))
                for k, v in _hctx["results"].items()}, _hctx_exp))
_syn_exp = {
    "copy32_hybrid_w32": (0.1021, 296734),
    "recall8_k2": (0.0698, 297933),
    "recall8_hybrid_w32": (0.2366, 296734),
    "recall8_tf128": (0.3787, 339200),
}
_syn_bad = []
for k, exp in _syn_exp.items():
    j = load(f"synthetic_tasks_v1_{k}.json")
    if (round(j["accuracy"], 4), j["params"]) != exp:
        _syn_bad.append((k, round(j["accuracy"], 4), j["params"]))
checks.append(("Wave 31 synthetic copy/recall diagnostics", not _syn_bad, _syn_bad, []))
_tf31_exp = {
    "d96_lr0.001": (3.2615, 3.2188, 0.001),
    "d192_lr0.001": (2.8728, 2.7986, 0.001),
    "d384_lr0.0003": (2.9547, 2.8900, 0.0003),
}
_tf31_bad = []
for k, exp in _tf31_exp.items():
    j = load(f"scaling_tf_tuned_v1_{k}.json")
    got = (round(j["val_bpc"], 4), round(j["test_bpc"], 4), j["lr"])
    if got != exp:
        _tf31_bad.append((k, got))
checks.append(("Wave 31 TF lr sweep extras", not _tf31_bad, _tf31_bad, []))
_q = load("quant_robustness_v1.json")["models"]
checks.append(("Wave 31 bf16/fp16 robustness",
               (round(_q["K2_M2_D315_10k"]["fp32_val_bpc"], 4),
                round(_q["K2_M2_D315_10k"]["bf16_val_bpc"], 4),
                round(_q["K2_M2_D315_10k"]["fp16_val_bpc"], 4)) == (2.2757, 2.2755, 2.2757)
               and (round(_q["K3_M3_D266_60k"]["fp32_val_bpc"], 4),
                    round(_q["K3_M3_D266_60k"]["bf16_val_bpc"], 4),
                    round(_q["K3_M3_D266_60k"]["fp16_val_bpc"], 4)) == (2.1724, 2.1726, 2.1724)
               and _q["K2_M2_D315_10k"]["bf16_weight_bytes"] == 297933 * 2,
               (round(_q["K2_M2_D315_10k"]["bf16_val_bpc"], 4),
                round(_q["K3_M3_D266_60k"]["bf16_val_bpc"], 4)), (2.2755, 2.1726)))
_ls = load("long_stream_64k_v1.json")["models"]
checks.append(("Wave 31 64k stream and cross-episode results",
               (round(_ls["K2_M2_D315_10k"]["continuous_bpc"], 4),
                round(_ls["K2_M2_D315_10k"]["reset64_bpc"], 4),
                round(_ls["K2_M2_D315_10k"]["delta_continuous_minus_reset64"], 4),
                round(_ls["K2_M2_D315_10k"]["cross_episode"]["delta_carry_minus_reset"], 4))
               == (2.2102, 2.2856, -0.0755, 0.0431)
               and (round(_ls["K3_M3_D266_60k"]["continuous_bpc"], 4),
                    round(_ls["K3_M3_D266_60k"]["reset64_bpc"], 4),
                    round(_ls["K3_M3_D266_60k"]["delta_continuous_minus_reset64"], 4),
                    round(_ls["K3_M3_D266_60k"]["cross_episode"]["delta_carry_minus_reset"], 4))
               == (2.0961, 2.1738, -0.0777, 0.0567),
               (round(_ls["K2_M2_D315_10k"]["delta_continuous_minus_reset64"], 4),
                round(_ls["K3_M3_D266_60k"]["delta_continuous_minus_reset64"], 4)),
               (-0.0755, -0.0777)))
_mem = load("memory_scaling_v1.json")["results"]
checks.append(("Wave 31 memory scaling",
               ([round(_mem[str(T)]["our_k2"]["peak_allocated_mb"], 2)
                 for T in (64, 256, 512, 1024)] == [26.49, 26.69, 26.95, 27.48])
               and ([round(_mem[str(T)]["tf_d384_ctx1024"]["peak_allocated_mb"], 2)
                     for T in (64, 256, 512, 1024)] == [27.22, 31.59, 46.34, 96.68]),
               ([round(_mem[str(T)]["our_k2"]["peak_allocated_mb"], 2) for T in (64, 1024)],
                [round(_mem[str(T)]["tf_d384_ctx1024"]["peak_allocated_mb"], 2) for T in (64, 1024)]),
               ([26.49, 27.48], [27.22, 96.68])))
_w31rep = (ROOT / "WAVE31_REPORT.md").read_text(encoding="utf-8")
for _needle in ["2.4522", "2.3449", "2.2508", "2.1482", "2.4490", "2.3437",
                "0.1021", "0.2366", "2.2102", "-0.0755", "26.49", "96.68", "296,734"]:
    checks.append((f"WAVE31_REPORT contains {_needle}", _needle in _w31rep, _needle in _w31rep, True))
_log31 = (ROOT / "HP_ARCH_EXPLORATION_LOG.md").read_text(encoding="utf-8")
for _needle in ["Wave 31", "2.4522", "2.2508", "2.4490", "2.3437", "2.2102",
                "-0.0755", "0.1021", "26.49"]:
    checks.append((f"HP_ARCH log Wave31 contains {_needle}", _needle in _log31, _needle in _log31, True))
_readme31 = (ROOT / "README.md").read_text(encoding="utf-8")
for _needle in ["Wave 31", "2.4522", "2.2508", "2.4490", "2.3437", "2.2102",
                "-0.0755", "0.1021", "26.49"]:
    checks.append((f"README Wave31 contains {_needle}", _needle in _readme31, _needle in _readme31, True))
for _fn in ("EXPERIMENT_LIST.md", "MAIN_TASK_CHECKLIST.md"):
    _t31 = (ROOT / _fn).read_text(encoding="utf-8")
    checks.append((f"{_fn} Wave31 values",
                   all(x in _t31 for x in ("Wave 31", "2.4522", "2.2508", "2.4490",
                                           "2.3437", "2.2102", "-0.0755", "0.1021",
                                           "26.49")), True, True))

bad = [c for c in checks if not c[1]]
for c in checks:
    print(("PASS" if c[1] else "FAIL"), c[0], c[2], "expected", c[3])
print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed")
assert not bad, bad
