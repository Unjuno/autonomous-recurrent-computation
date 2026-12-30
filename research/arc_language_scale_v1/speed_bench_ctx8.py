"""GPU inference speed: verified torch ARC (prep4/horizon8) vs GPT match/strong.

Both run on the same CUDA GPU in FP32. End-to-end includes ARC input bit
encoding + rollout + nearest-code decode, or Transformer forward + argmax.
Batch 512 (throughput) and batch 1 (latency); median of 50 synchronized reps
after 5 warmups. Weights from training runs (--save-weights).
"""
from __future__ import annotations
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from language_data_ctx8 import CTX, VOCAB, bits_for_ids, get_data  # noqa: E402
from arc_core_torch import rollout_torch  # noqa: E402
from baseline_tf_ctx8 import CONFIGS, CausalGPT  # noqa: E402

REPS = 50
WARMUP = 5
BATCHES = (1, 512)


def median_ms_gpu(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts)), float(np.min(ts)), float(np.max(ts))


def bench_arc(width, seed, batch, device, times_t, codes_t):
    data = get_data()
    ids = torch.tensor(data["test_eval"]["x_ids"][:batch].astype(np.int64), dtype=torch.long, device=device)
    state = torch.load(HERE / "weights" / f"ctx8_prep4_arc_N{width}_prep4_s{seed}.pt",
                       map_location=device, weights_only=True)
    w = state["raw"].to(device)
    bitshifts = torch.arange(4, device=device, dtype=torch.long)
    zeros_pad = torch.zeros((batch, width - 32), dtype=torch.float32, device=device)

    def e2e():
        bits = (((ids.unsqueeze(-1) >> bitshifts) & 1).to(torch.float32) * 2.0 - 1.0).reshape(batch, 32)
        x = torch.cat([bits, zeros_pad], dim=1)
        out = rollout_torch(x, w, 8)[:, times_t]
        d2 = ((out[:, None, :] - codes_t[None, :, :]) ** 2).sum(-1)
        return d2.argmin(dim=1)

    med, mn, mx = median_ms_gpu(e2e)
    return {"model": f"ARC_N{width}_prep4", "width": width, "seed": seed, "batch": batch,
            "e2e_ms_median": med, "e2e_ms_min": mn, "e2e_ms_max": mx,
            "e2e_ms_per_window_median": med / batch,
            "decode_checksum": int(e2e().sum().item() % 16)}


def bench_tf(model_name, seed, batch, device, ttag="ctx8_tf"):
    data = get_data()
    ids = torch.tensor(data["test_eval"]["x_ids"][:batch].astype(np.int64), dtype=torch.long, device=device)
    cfg = CONFIGS[model_name]
    net = CausalGPT(VOCAB, CTX, cfg["d"], cfg["heads"], cfg["layers"], cfg["ff"]).to(device)
    state = torch.load(HERE / "weights" / f"{ttag}_{model_name}_s{seed}.pt",
                       map_location=device, weights_only=True)
    net.load_state_dict(state)
    net.eval()

    def e2e():
        with torch.no_grad():
            return net(ids)[:, -1, :].argmax(dim=-1)

    med, mn, mx = median_ms_gpu(e2e)
    return {"model": model_name, "seed": seed, "batch": batch,
            "e2e_ms_median": med, "e2e_ms_min": mn, "e2e_ms_max": mx,
            "e2e_ms_per_window_median": med / batch,
            "decode_checksum": int(e2e().sum().item() % 16)}


def main():
    device = torch.device("cuda")
    torch.cuda.synchronize()
    codes_t = torch.tensor(bits_for_ids(np.arange(VOCAB)), dtype=torch.float32, device=device)
    times_t = torch.tensor([4, 5, 6, 7], dtype=torch.long, device=device)
    arc, tf = [], []
    for batch in BATCHES:
        for w in (64, 128, 256, 512):
            for s in (0, 1, 2):
                r = bench_arc(w, s, batch, device, times_t, codes_t)
                arc.append(r)
                print("ARC", w, s, "B", batch, round(r["e2e_ms_median"], 3), flush=True)
        for m in ("TF_match_N64", "TF_match_N128", "TF_match_N256", "TF_match_N512", "TF_strong_d128L4"):
            for s in (0, 1, 2):
                r = bench_tf(m, s, batch, device)
                tf.append(r)
                print(m, s, "B", batch, round(r["e2e_ms_median"], 3), flush=True)
    pairs = []
    for batch in BATCHES:
        for w in (64, 128, 256, 512):
            a_ms = float(np.median([r["e2e_ms_median"] for r in arc
                                    if r["width"] == w and r["batch"] == batch]))
            t_ms = float(np.median([r["e2e_ms_median"] for r in tf
                                    if r["model"] == f"TF_match_N{w}" and r["batch"] == batch]))
            pairs.append({"batch": batch, "arc": f"ARC_N{w}_prep4", "tf": f"TF_match_N{w}",
                          "arc_ms_median_seeds": a_ms, "tf_ms_median_seeds": t_ms,
                          "tf_speedup_vs_arc": a_ms / t_ms, "arc_speedup_vs_tf": t_ms / a_ms})
        w = 512
        a_ms = float(np.median([r["e2e_ms_median"] for r in arc
                                if r["width"] == w and r["batch"] == batch]))
        t_ms = float(np.median([r["e2e_ms_median"] for r in tf
                                if r["model"] == "TF_strong_d128L4" and r["batch"] == batch]))
        pairs.append({"batch": batch, "arc": "ARC_N512_prep4", "tf": "TF_strong_d128L4",
                      "arc_ms_median_seeds": a_ms, "tf_ms_median_seeds": t_ms,
                      "tf_speedup_vs_arc": a_ms / t_ms, "arc_speedup_vs_tf": t_ms / a_ms,
                      "note": "not budget matched: strong ref ~3.05x ARC N512 params/MAC"})
    out = {
        "study": "arc_language_scale_ctx8_speed_v1",
        "protocol": "CUDA GPU FP32, same GPU for both; batch512 and batch1 deterministic test windows; e2e encode+forward+decode; median of 50 synchronized reps after 5 warmups. ARC uses verified torch implementation.",
        "arc": arc, "transformer": tf, "pairs": pairs,
        "limits": "GPU latency includes Python/launch overhead; single-GPU laptop RTX3080; not a frontier equal-quality speed claim.",
    }
    (HERE / "speed_bench_ctx8.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
