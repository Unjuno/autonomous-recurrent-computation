"""Summarize all Wave 28 scaling experiments into JSON + Markdown tables/fits."""
from __future__ import annotations
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
OUT_JSON = R / "scaling_v1_summary.json"
OUT_MD = HERE / "SCALING_REPORT.md"


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def linfit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return {"slope": 0.0, "intercept": my, "r2": 0.0}
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"slope": b, "intercept": a, "r2": r2}


def main():
    summary = {"study": "scaling_v1_summary"}

    # ---- width scaling K2 M2 I2 ----
    width_points = []
    # D=315 anchor from existing frontier K2 result (identical recipe)
    anchors = {315: ("mm_frontier_v1_K2_M2_D315.json", "frontier_anchor")}
    for D in (64, 128, 192, 256, 315, 384, 480, 640):
        if D in anchors:
            j = load(anchors[D][0]); src = anchors[D][1]
        else:
            f = R / f"scaling_width_v1_D{D}.json"
            if not f.exists():
                continue
            j = json.loads(f.read_text(encoding="utf-8")); src = f.name
        if j.get("val_bpc") is None:
            continue
        width_points.append({
            "D": D, "params": j["params"], "mac": j["mac_per_token_approx"],
            "val_bpc": j["val_bpc"], "test_bpc": j["test_bpc"],
            "wall_seconds": j.get("wall_seconds"), "source": src,
        })
    width_points.sort(key=lambda r: r["D"])
    summary["width"] = {"points": width_points}
    if len(width_points) >= 3:
        xs_mac = [math.log10(p["mac"]) for p in width_points]
        xs_par = [math.log10(p["params"]) for p in width_points]
        yv = [p["val_bpc"] for p in width_points]
        yt = [p["test_bpc"] for p in width_points]
        summary["width"]["fit_val_vs_log10_mac"] = linfit(xs_mac, yv)
        summary["width"]["fit_test_vs_log10_mac"] = linfit(xs_mac, yt)
        summary["width"]["fit_val_vs_log10_params"] = linfit(xs_par, yv)
        summary["width"]["fit_test_vs_log10_params"] = linfit(xs_par, yt)
        # within-target subset D<=315
        sub = [p for p in width_points if p["params"] <= 298368 and p["mac"] <= 294912]
        if len(sub) >= 3:
            summary["width"]["fit_within_budget_val_vs_log10_mac"] = linfit(
                [math.log10(p["mac"]) for p in sub], [p["val_bpc"] for p in sub])

    # ---- TF width reference ----
    tf_points = []
    for d in (48, 64, 96, 128, 192, 256, 384):
        f = R / f"scaling_tf_v1_d{d}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("val_bpc") is None:
            continue
        tf_points.append({"d": d, "params": j["params"], "mac": j["mac_per_token_approx"],
                          "val_bpc": j["val_bpc"], "test_bpc": j["test_bpc"],
                          "wall_seconds": j.get("wall_seconds")})
    tf_points.sort(key=lambda r: r["d"])
    summary["tf_width"] = {"points": tf_points}
    if len(tf_points) >= 3:
        xs_mac = [math.log10(p["mac"]) for p in tf_points]
        summary["tf_width"]["fit_val_vs_log10_mac"] = linfit(
            xs_mac, [p["val_bpc"] for p in tf_points])
        summary["tf_width"]["fit_test_vs_log10_mac"] = linfit(
            xs_mac, [p["test_bpc"] for p in tf_points])

    # ---- topology x budget scaling ----
    topo = {}
    # s=1.0 anchors from mm_frontier_v1
    base_names = {
        "1.0": {1: "mm_frontier_v1_K1_M1_D412.json",
                2: "mm_frontier_v1_K2_M2_D315.json",
                3: "mm_frontier_v1_K3_M3_D266.json",
                4: "mm_frontier_v1_K4_M4_D235.json"},
    }
    for s, kmap in base_names.items():
        for K, fn in kmap.items():
            j = load(fn)
            topo.setdefault(s, {})[str(K)] = {
                "D": j["D"], "params": j["params"], "mac": j["mac_per_token_approx"],
                "val_bpc": j["val_bpc"], "test_bpc": j["test_bpc"]}
    for f in sorted(R.glob("scaling_topology_v1_*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("val_bpc") is None:
            continue
        s = str(j["scale"]); K = str(j["K"])
        topo.setdefault(s, {})[K] = {
            "D": j["D"], "params": j["params"], "mac": j["mac_per_token_approx"],
            "val_bpc": j["val_bpc"], "test_bpc": j["test_bpc"],
            "wall_seconds": j.get("wall_seconds")}
    by_scale = {}
    for s, km in sorted(topo.items(), key=lambda kv: float(kv[0])):
        if all(k in km for k in ("1", "2", "3", "4")):
            best = min(km, key=lambda k: km[k]["val_bpc"])
            by_scale[s] = {"best_K": int(best), "best_val_bpc": km[best]["val_bpc"],
                           "per_K": km}
        else:
            by_scale[s] = {"best_K": None, "per_K": km}
    summary["topology"] = {"by_scale": by_scale}

    # ---- token scaling K2 D315 ----
    token_points = []
    # existing 2k and 10k points
    j2 = load("mm_frontier_v1_K2_M2_D315.json")
    token_points.append({"steps": 2000, "tokens": 2000 * 16 * 64,
                         "val_bpc": j2["val_bpc"], "test_bpc": j2["test_bpc"],
                         "wall_seconds": j2.get("wall_seconds"),
                         "source": "mm_frontier_v1_K2_M2_D315.json"})
    j10 = load("mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json")
    token_points.append({"steps": 10000, "tokens": 10000 * 16 * 64,
                         "val_bpc": j10["val_bpc"], "test_bpc": j10["test_bpc"],
                         "wall_seconds": j10.get("wall_seconds"),
                         "source": "mm_k2_validate_v1_D315_M2_I2_e32_10k_s0.json"})
    for f in sorted(R.glob("scaling_tokens_v1_steps*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        if j.get("val_bpc") is None:
            continue
        token_points.append({"steps": j["steps"], "tokens": j["steps"] * j["batch"] * j["seq"],
                             "val_bpc": j["val_bpc"], "test_bpc": j["test_bpc"],
                             "wall_seconds": j.get("wall_seconds"), "source": f.name})
    token_points.sort(key=lambda r: r["tokens"])
    summary["tokens"] = {"points": token_points}
    if len(token_points) >= 3:
        xs = [math.log10(p["tokens"]) for p in token_points]
        summary["tokens"]["fit_val_vs_log10_tokens"] = linfit(xs, [p["val_bpc"] for p in token_points])
        summary["tokens"]["fit_test_vs_log10_tokens"] = linfit(xs, [p["test_bpc"] for p in token_points])

    # ---- context eval K2 10k ----
    f = R / "eval_k2_10k_context_v1.json"
    if f.exists():
        j = json.loads(f.read_text(encoding="utf-8"))
        summary["context_k2_10k"] = {"results": j["results"],
                                     "params": j["params"], "mac": j["mac_per_token"]}
    f = R / "context_extrapolation_k2_10k_fair_v1.json"
    if f.exists():
        j = json.loads(f.read_text(encoding="utf-8"))
        summary["context_k2_10k_fair"] = j

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # ---- Markdown report ----
    lines = ["# Scaling Report v1 (derived architecture; NOT Original ARC)", ""]
    lines.append("All runs seed0 unless noted; derived dense multi-matrix recurrence (K2_M2_I2 e_in=32 by default), ")
    lines.append("2k steps / batch16 / seq64 / Adam cosine lr3e-3->3e-4 / EMA0.99. D>315 or scale s>1 are over the 0.1x target budget and are scaling diagnostics only.")
    lines.append("")
    lines.append("## 1. Width scaling (K2 M2 I2, D=64..640)")
    lines.append("")
    lines.append("| D | params | MAC/token | val_bpc | test_bpc | wall(s) | source |")
    lines.append("|---:|---:|---:|---:|---:|---:|---|")
    for p in width_points:
        lines.append(f"| {p['D']} | {p['params']:,} | {p['mac']:,} | {p['val_bpc']:.4f} | {p['test_bpc']:.4f} | {p['wall_seconds']:.1f} | {p['source']} |")
    if "fit_val_vs_log10_mac" in summary["width"]:
        fv = summary["width"]["fit_val_vs_log10_mac"]; ft = summary["width"]["fit_test_vs_log10_mac"]
        lines.append("")
        lines.append(f"Power-law fit (log10 MAC): val slope {fv['slope']:.3f} bpc/decade (R2={fv['r2']:.3f}); test slope {ft['slope']:.3f} (R2={ft['r2']:.3f}).")
        fvp = summary["width"]["fit_val_vs_log10_params"]
        lines.append(f"Power-law fit (log10 params): val slope {fvp['slope']:.3f} bpc/decade (R2={fvp['r2']:.3f}).")
        if "fit_within_budget_val_vs_log10_mac" in summary["width"]:
            sub = summary["width"]["fit_within_budget_val_vs_log10_mac"]
            lines.append(f"Within target budget (D<=315): val slope {sub['slope']:.3f} (R2={sub['r2']:.3f}).")
        if len(width_points) >= 2:
            a, b = width_points[0], width_points[-1]
            s_first = (width_points[1]["val_bpc"] - a["val_bpc"]) / math.log10(width_points[1]["mac"] / a["mac"])
            s_last = (b["val_bpc"] - width_points[-2]["val_bpc"]) / math.log10(b["mac"] / width_points[-2]["mac"])
            lines.append(f"Local val slopes: {s_first:.3f} bpc/decade (first step) -> {s_last:.3f} (last step), i.e. diminishing returns at fixed 2k steps.")
    lines.append("")
    lines.append("## 2. Transformer reference scaling (L2, ff=2d, ctx64, AdamW lr1e-3 const, 2k)")
    lines.append("")
    lines.append("| d | params | MAC/token | val_bpc | test_bpc | wall(s) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for p in tf_points:
        lines.append(f"| {p['d']} | {p['params']:,} | {p['mac']:,} | {p['val_bpc']:.4f} | {p['test_bpc']:.4f} | {p['wall_seconds']:.1f} |")
    if "fit_val_vs_log10_mac" in summary["tf_width"]:
        fv = summary["tf_width"]["fit_val_vs_log10_mac"]; ft = summary["tf_width"]["fit_test_vs_log10_mac"]
        lines.append("")
        lines.append(f"TF power-law fit (log10 MAC): val slope {fv['slope']:.3f} (R2={fv['r2']:.3f}); test slope {ft['slope']:.3f} (R2={ft['r2']:.3f}).")
    lines.append("")
    lines.append("## 3. Topology x compute-budget scaling (K=M=I, D=s*baseD; s=1.0 = target budget)")
    lines.append("")
    lines.append("| scale s | K | D | params | MAC | val_bpc | test_bpc |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    for s, km in sorted(topo.items(), key=lambda kv: float(kv[0])):
        for K in sorted(km, key=int):
            r = km[K]
            lines.append(f"| {s} | {K} | {r['D']} | {r['params']:,} | {r['mac']:,} | {r['val_bpc']:.4f} | {r['test_bpc']:.4f} |")
    lines.append("")
    lines.append("Best K by val per scale: " + ", ".join(
        f"s={s}: K{v['best_K']} ({v['best_val_bpc']:.4f})" if v.get("best_K") else f"s={s}: incomplete"
        for s, v in sorted(by_scale.items(), key=lambda kv: float(kv[0]))))
    lines.append("")
    lines.append("## 4. Token/step scaling (K2_M2_D315)")
    lines.append("")
    lines.append("| steps | tokens | val_bpc | test_bpc | wall(s) | source |")
    lines.append("|---:|---:|---:|---:|---:|---|")
    for p in token_points:
        lines.append(f"| {p['steps']} | {p['tokens']:,} | {p['val_bpc']:.4f} | {p['test_bpc']:.4f} | {p['wall_seconds']:.1f} | {p['source']} |")
    if "fit_val_vs_log10_tokens" in summary["tokens"]:
        fv = summary["tokens"]["fit_val_vs_log10_tokens"]; ft = summary["tokens"]["fit_test_vs_log10_tokens"]
        lines.append("")
        lines.append(f"Fit: val {fv['slope']:.3f} bpc/decade tokens (R2={fv['r2']:.3f}); test {ft['slope']:.3f} (R2={ft['r2']:.3f}).")
    lines.append("")
    lines.append("## 5. Context-length scaling (K2_M2_D315 10k checkpoint, trained seq64)")
    lines.append("")
    if "context_k2_10k" in summary:
        lines.append("| eval seq | val_bpc | test_bpc | wall(s) |")
        lines.append("|---:|---:|---:|---:|")
        for k in ("64", "128", "256", "512", "1024"):
            if k in summary["context_k2_10k"]["results"]:
                r = summary["context_k2_10k"]["results"][k]
                lines.append(f"| {k} | {r['val_bpc']:.4f} | {r['test_bpc']:.4f} | {r.get('wall_seconds', 0):.1f} |")
        r1024 = summary["context_k2_10k"]["results"].get("1024", {})
        if "val_chunks64_bpc" in r1024:
            lines.append("")
            lines.append("seq1024 per-64-token chunk bpc (val): " + ", ".join(f"{v:.4f}" for v in r1024["val_chunks64_bpc"]))
        if "test_chunks64_bpc" in r1024:
            lines.append("seq1024 per-64-token chunk bpc (test): " + ", ".join(f"{v:.4f}" for v in r1024["test_chunks64_bpc"]))
    if "context_k2_10k_fair" in summary:
        lines.append("")
        lines.append("Matched-window fair control (continuous vs reset64):")
        for seq, d in summary["context_k2_10k_fair"]["windows"].items():
            for split in ("val", "test"):
                r = d[split]
                lines.append(f"- seq{seq} {split}: continuous {r['continuous_val_bpc']:.4f} vs reset64 {r['reset64_val_bpc']:.4f} (delta {r['delta_continuous_minus_reset64_bpc']:.4f}), first64 diff {r['first64_max_abs_logit_diff']:.1f}")
    lines.append("")
    lines.append("Limits: single seed, single dataset (enwik8 20MB bytes), short 2k steps except token-scaling points; over-budget D>315/s>1 points are diagnostics, not target claims; derived, NOT Original ARC.")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT_JSON, "and", OUT_MD)
    print(f"width points={len(width_points)} tf points={len(tf_points)} token points={len(token_points)} topology scales={sorted(topo)}")


if __name__ == "__main__":
    main()
