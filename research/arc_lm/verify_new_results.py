"""Verify committed 20MB enwik8 step-loop numbers against their JSON artifacts and docs."""
import json
import math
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

bad = [c for c in checks if not c[1]]
for c in checks:
    print(("PASS" if c[1] else "FAIL"), c[0], c[2], "expected", c[3])
print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed")
assert not bad, bad
