"""GPU inference speed on 64MiB TinyStories train-prefix full-epoch models."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "arc_language_scale_v1"))
from tinystories_data_train64 import CTX, VOCAB, codebook, get_data  # noqa: E402
from arc_core_torch import rollout_torch  # noqa: E402
from train_tf_ts import CONFIGS, CausalGPT, pad_batch  # noqa: E402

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


def bench_arc(tag, seed, batch, device, width=256):
    data = get_data()
    state = torch.load(HERE / "weights" / f"{tag}_arc_N{width}_s{seed}.pt",
                       map_location=device, weights_only=True)
    w = state["raw"].to(device)
    prep = int(state["prep"])
    scheme = str(state["codebook"])
    out_bits = int(state["out_bits"])
    horizon = prep + out_bits
    codes = torch.tensor(codebook(scheme), dtype=torch.float32, device=device)
    times = torch.tensor(list(range(prep, horizon)), dtype=torch.long, device=device)
    ids = torch.tensor(data["test_eval"]["x_ids"][:batch].astype(np.int64), dtype=torch.long, device=device)
    bitshifts = torch.arange(4, device=device, dtype=torch.long)
    zeros_pad = torch.zeros((batch, width - 32), dtype=torch.float32, device=device)

    def e2e():
        bits = (((ids.unsqueeze(-1) >> bitshifts) & 1).to(torch.float32) * 2.0 - 1.0).reshape(batch, 32)
        x = torch.cat([bits, zeros_pad], dim=1)
        out = rollout_torch(x, w, horizon)[:, times]
        d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
        return d2.argmin(dim=1)

    med, mn, mx = median_ms_gpu(e2e)
    return {"model": tag, "seed": seed, "batch": batch, "width": width,
            "codebook": scheme, "horizon": horizon,
            "e2e_ms_median": med, "e2e_ms_min": mn,
            "e2e_ms_max": mx, "e2e_ms_per_window_median": med / batch,
            "decode_checksum": int(e2e().sum().item() % 16)}


def bench_tf(tag, model_name, seed, batch, device):
    data = get_data()
    cfg = CONFIGS[model_name]
    L, pad = cfg["L"], cfg["L"] - CTX
    net = CausalGPT(VOCAB, L, pad, cfg["d"], cfg["heads"], cfg["layers"], cfg["ff"]).to(device)
    if tag == "rand":
        torch.manual_seed(seed + 9000)
    else:
        blob = torch.load(HERE / "weights" / f"{tag}_{model_name}_s{seed}.pt",
                          map_location=device, weights_only=True)
        net.load_state_dict(blob["state"])
    net.eval()
    ids = torch.tensor(pad_batch(data["test_eval"]["x_ids"][:batch], L),
                       dtype=torch.long, device=device)

    def e2e():
        with torch.no_grad():
            return net(ids)[:, -1, :].argmax(dim=-1)

    med, mn, mx = median_ms_gpu(e2e)
    return {"model": model_name, "tag": tag, "seed": seed, "batch": batch,
            "e2e_ms_median": med, "e2e_ms_min": mn, "e2e_ms_max": mx,
            "e2e_ms_per_window_median": med / batch,
            "decode_checksum": int(e2e().sum().item() % 16)}


def main():
    device = torch.device("cuda")
    arc, tf = [], []
    for batch in BATCHES:
        for tag, width, seeds in (("w768_s48_arc", 768, (0, 1)),):
            for s in seeds:
                r = bench_arc(tag, s, batch, device, width=width)
                arc.append(r)
                print(tag, s, "B", batch, round(r["e2e_ms_median"], 3), flush=True)
        for tag, m, seeds in (("w768_s48_tf_match", "TF_match_H19_w768", (0,)),
                              ("w768_s48_tf_strong", "TF_strong_H19_w768", (0,))):
            for s in seeds:
                r = bench_tf(tag, m, s, batch, device)
                tf.append(r)
                print(tag, s, "B", batch, round(r["e2e_ms_median"], 3), flush=True)
    pairs = []
    for batch in BATCHES:
        def med(arr, pred):
            return float(np.median([r["e2e_ms_median"] for r in arr
                                    if pred(r) and r["batch"] == batch]))
        a768 = med(arc, lambda r: r["model"] == "w768_s48_arc")
        t_m = med(tf, lambda r: r["model"] == "TF_match_H19_w768")
        t_s = med(tf, lambda r: r["model"] == "TF_strong_H19_w768")
        pairs.append({
            "batch": batch, "arc": "ARC768_lr8e-4_simplex15_H19_sigma0.5 (48MiB split, seeds0,1)",
            "tf": "TF_match_H19_w768 (48MiB split, seed0)",
            "arc_ms": a768, "tf_ms": t_m,
            "tf_speedup_vs_arc": a768 / t_m,
            "arc_speedup_vs_tf": t_m / a768,
            "note": "matched params/MAC at width768 (588892 vs589824, 11227632 vs11206656)",
        })
        pairs.append({
            "batch": batch, "arc": "ARC768_lr8e-4_simplex15_H19_sigma0.5 (48MiB split, seeds0,1)",
            "tf": "TF_strong_H19_w768 (1.5x budget, 48MiB split, seed0)",
            "arc_ms": a768, "tf_ms": t_s,
            "tf_speedup_vs_arc": a768 / t_s,
            "arc_speedup_vs_tf": t_s / a768,
            "note": "stronger-than-width768 reference (884520 params/16853760 MAC)",
        })
    out = {
        "study": "arc_tinystories_w768_slice48_speed_v1",
        "protocol": "CUDA RTX3080 Laptop GPU FP32, same GPU both; deterministic test windows; median 50 synchronized reps after 5 warmups; e2e encode+forward+decode; batch512 and batch1.",
        "arc": arc, "transformer": tf, "pairs": pairs,
        "limits": "GPU latency includes Python/launch overhead; single GPU; fresh trained seed weights; not equal-quality speed claim.",
    }
    (HERE / "speed_bench_s48.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(pairs, indent=2))


if __name__ == "__main__":
    main()
