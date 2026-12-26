"""Verify committed 20MB enwik8 step-loop numbers against their JSON artifacts and docs."""
import json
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

# docs text references
readme = (ROOT / "README.md").read_text(encoding="utf-8")
for needle in ["2.340", "2.287", "2.267", "2.172", "2.111", "2.101", "15,534,796", "2.369", "2.2635", "2.0935"]:
    checks.append((f"README contains {needle}", needle in readme, needle in readme, True))

bad = [c for c in checks if not c[1]]
for c in checks:
    print(("PASS" if c[1] else "FAIL"), c[0], c[2], "expected", c[3])
print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed")
assert not bad, bad
