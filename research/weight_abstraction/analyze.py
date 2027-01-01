"""Recompute paired bootstrap intervals and verdicts from both raw tables."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .experiment import ARMS, TASKS, TRIALS, jobs_for


def read_trials(path, model):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = set(jobs_for(model))
    table = {}
    for row in rows:
        key = int(row.pop("seed")), row.pop("task"), row.pop("arm")
        if key not in keys or key in table:
            raise ValueError(f"unknown or duplicate trial {key}")
        data = {name: float(v) for name, v in row.items()}
        if not np.isfinite(list(data.values())).all():
            raise ValueError(f"non-finite values {key}")
        table[key] = data
    if table.keys() != keys:
        raise ValueError(f"missing {keys - table.keys()}")
    return table


def correlation(x, y):
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((xc**2).sum(-1) * (yc**2).sum(-1))
    if np.any(denom == 0):
        raise ValueError("undefined correlation")
    return (xc*yc).sum(-1)/denom


def interval(point, replicates):
    lo, hi = np.quantile(replicates, [0.025, 0.975])
    return np.array([point, lo, hi])


def assoc(x, y, indices):
    return interval(correlation(x, y), correlation(x[indices], y[indices]))


def delta(x, y, indices):
    diff = x - y
    return interval(np.median(diff), np.median(diff[indices], axis=1))


def corr_verdict(stat):
    point, lo, hi = stat
    if point >= 0.5 and lo > 0:
        return "PASS"
    return "FAIL" if hi <= 0 else "UNCERTAIN"


def treatment_verdict(entropy, effects):
    if any(lo <= 0 for _, lo, _ in entropy):
        return "UNCERTAIN"
    return effect_verdict(effects)


def effect_verdict(effects):
    if all(lo > 0 for _, lo, _ in effects):
        return "PASS"
    return "FAIL" if any(hi <= 0 for _, _, hi in effects) else "UNCERTAIN"


def fmt(stat):
    return " ".join(f"{v:.6g}" for v in stat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).parent)
    folder = parser.parse_args().folder
    indices = np.random.default_rng(20270101).integers(TRIALS, size=(10000, TRIALS))
    data = read_trials(folder / "arc.csv", "arc")
    data.update(read_trials(folder / "mlp.csv", "mlp"))
    report(data, indices, False)
    report(read_trials(folder / "followup.csv", "followup"), indices, True)
    baseline = timing_report(folder / "timing.csv", indices)
    probe_report(folder / "probe.csv", baseline, indices)


def probe_report(path, baseline, indices):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = range(2*TRIALS, 3*TRIALS)
    if [int(r["seed"]) for r in rows] != list(seeds):
        raise ValueError("unexpected probe seeds")

    def column(key):
        vec = np.array([float(row[key]) for row in rows])
        if not np.isfinite(vec).all():
            raise ValueError(key)
        return vec

    np.testing.assert_allclose(column("iid"), baseline, rtol=0, atol=1e-6)
    print("Activation probe. Median correlation, swap drop, control drop, paired excess, interval, wins")
    for t in (1, 2):
        x, y = column(f"swap{t}"), column(f"control{t}")
        med = np.median(column(f"correlation{t}"))
        print(t, fmt([med, np.median(x), np.median(y)]), fmt(delta(x, y, indices)), int(sum(x>y)))


def timing_report(path, indices):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {(int(r.pop("seed")), r.pop("arm")): r for r in rows}
    keys = {(s, a) for s in range(TRIALS, 3*TRIALS) for a in ("once", "every")}
    if len(rows) != len(table) or table.keys() != keys:
        raise ValueError("missing, unexpected or duplicate timing data")
    for row in table.values():
        if not np.isfinite([float(v) for v in row.values()]).all():
            raise ValueError("invalid timing result")
    for start in (TRIALS, 2*TRIALS):
        seeds = range(start, start + TRIALS)
        print("Timing", seeds, "medians once, every, improvement, interval, wins")
        effects = []
        for k, sign in (("ood", 1), ("perm_mse", -1), ("pair_mse", -1)):
            x, y = [np.array([float(table[s, arm][k]) for s in seeds])
                    for arm in ("once", "every")]
            stat = delta(sign*x, sign*y, indices)
            effects.append(stat)
            print(k, fmt([np.median(x), np.median(y)]), fmt(stat), int(sum(sign*(x-y) > 0)))
        if start == 2*TRIALS:
            print("Timing confirmation", effect_verdict(effects))
    return np.array([float(table[s, "once"]["iid"]) for s in range(2*TRIALS, 3*TRIALS)])


def report(data, indices, followup):
    seeds = range(TRIALS, 2*TRIALS) if followup else range(TRIALS)
    print("Seeds", seeds, "trials", len(data))

    def values(arm, key, task="spread"):
        return np.array([data[i, task, arm][key] for i in seeds])

    fields = ("entropy1", "gini1", "cosine1", "iid", "ood", "perm_mse", "pair_mse",
              "grad_entropy", "grad_mse")
    print("Medians", *fields)
    for task in TASKS:
        for arm in (*ARMS, "mlp", "block_mean", "block_contrast"):
            if (seeds.start, task, arm) not in data:
                continue
            print(task, arm, fmt([np.median(values(arm, k, task)) for k in fields]))
    if followup:
        print("Projection comparison. Paired OOD score gains for block_mean")
        for task in TASKS:
            for other in ("base", "block_contrast"):
                stat = delta(values("block_mean", "ood", task), values(other, "ood", task), indices)
                print(task, other, fmt(stat))
    print("Same ARC matrix, spread task. Medians by readout time")
    for key in ("iid", "perm_mse", "grad_entropy", "grad_mse"):
        print(key, fmt([np.median(values("base", key + suffix))
                        for suffix in ("_t1", "_t2", "")]))
    print("Spread correlations. Point, lower and upper 95% endpoints")
    for arm, layer in (("base", "1"), ("mlp", "1"), ("mlp", "2")):
        if followup and arm == "mlp":
            continue
        features = ["entropy" + layer, "cosine" + layer]
        if layer == "1":
            features.append("grad_entropy")
        for feature in features:
            for key, sign in (("perm_mse", -1), ("ood", 1), ("pair_mse", -1)):
                stat = assoc(values(arm, feature), sign * values(arm, key), indices)
                primary = arm == "base" and key == "perm_mse" and feature.endswith("1")
                print(arm, feature, key, fmt(stat), corr_verdict(stat) if primary else "aux")
    print("Spread treatment. Positive = improvement, paired median with interval")
    entropy, effects = [], []
    for control in ("base", "sham"):
        for key, sign in (("entropy1", 1), ("perm_mse", -1), ("pair_mse", -1), ("ood", 1)):
            stat = delta(sign*values("equalize", key), sign*values(control, key), indices)
            (entropy if key == "entropy1" else effects).append(stat)
            print(control, key, fmt(stat))
    print("H3", treatment_verdict(entropy, effects))


if __name__ == "__main__":
    main()
