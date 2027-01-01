"""Same-process latency comparison: hybrid vs packed-ARC graph vs matched TF.

All four models execute on the same GPU in one process back-to-back to avoid
cross-session clock/environment drift. Hybrid uses its trained raw checkpoint
(s0); packed-ARC and TF baselines use the exact same model graphs/shapes as the
reported baselines with deterministic random initial weights because their
saved next128 weights are not present locally. Latency depends only on graph
shapes/ops, not weight values. Report ratios and absolute medians; this is not
a quality claim.
"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research" / "arc_tinystories_next128_v1"))
sys.path.insert(0, str(ROOT / "research" / "arc_language_scale_v1"))
from tinystories_data_next128 import CTX, VOCAB, codebook, get_data  # noqa: E402
from arc_core_torch import rollout_torch  # noqa: E402
from train_tf_ts import CONFIGS, CausalGPT, pad_batch  # noqa: E402
from run_psarc_hybrid import HybridARC, OUT_BITS  # noqa: E402
from speed_bench_hybrid_fast import HybridFastEval  # noqa: E402

REPS = 50
WARMUP = 5


def median_ms(fn):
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


def main():
    device = torch.device("cuda")
    torch.set_num_threads(1)
    data = get_data()
    codes = torch.tensor(codebook("simplex15"), dtype=torch.float32, device=device)
    blob = torch.load(HERE / "weights" / "hyb_next128_psarc_head_k6_w387_p16_s0.pt",
                      map_location=device, weights_only=True)
    cfg = blob["cfg"]
    hyb_impl = HybridARC(cfg, 0, device, init="orth", inject_scale=7.0).to(device)
    hyb_impl.load_state_dict(blob["state_dict"])
    hyb_impl.eval()
    hyb_fast = HybridFastEval(cfg, 0, device, init="orth", inject_scale=7.0).to(device)
    hyb_fast.load_state_dict(blob["state_dict"])
    hyb_fast.eval()
    # Synthetic packed ARC graph (same shape/ops as n128 ARC1024 baseline).
    torch.manual_seed(0)
    w_arc = torch.randn(1024, 1024, device=device)
    zeros_pad = torch.zeros((512, 1024 - 32), dtype=torch.float32, device=device)
    bitshifts = torch.arange(4, device=device, dtype=torch.long)
    # Synthetic TF graphs.
    tf_cfg = CONFIGS["TF_match_H19_w1024"]
    torch.manual_seed(9000)
    tf_match = CausalGPT(VOCAB, tf_cfg["L"], tf_cfg["L"] - CTX, tf_cfg["d"],
                         tf_cfg["heads"], tf_cfg["layers"], tf_cfg["ff"]).to(device)
    tf_match.eval()
    tf_cfg_s = CONFIGS["TF_strong_H19_w1024"]
    torch.manual_seed(9000)
    tf_strong = CausalGPT(VOCAB, tf_cfg_s["L"], tf_cfg_s["L"] - CTX, tf_cfg_s["d"],
                          tf_cfg_s["heads"], tf_cfg_s["layers"], tf_cfg_s["ff"]).to(device)
    tf_strong.eval()
    rows = []
    for batch in (1, 512):
        ids_np = data["test_eval"]["x_ids"][:batch]
        ids = torch.tensor(ids_np.astype(np.int64), dtype=torch.long, device=device)
        tf_ids = torch.tensor(pad_batch(ids_np, tf_cfg["L"]), dtype=torch.long, device=device)

        def hyb_e2e(net):
            with torch.no_grad():
                return net(ids).argmax(dim=-1)

        def arc_e2e():
            with torch.no_grad():
                bits = (((ids.unsqueeze(-1) >> bitshifts) & 1).to(torch.float32) * 2.0 - 1.0).reshape(batch, 32)
                x = torch.cat([bits, zeros_pad[:batch]], dim=1)
                out = rollout_torch(x, w_arc, 19)[:, 4:19]
                d2 = ((out[:, None, :] - codes[None, :, :]) ** 2).sum(-1)
                return d2.argmin(dim=1)

        def tf_e2e(net):
            with torch.no_grad():
                return net(tf_ids)[:, -1, :].argmax(dim=-1)

        res = {}
        for name, fn in (
            ("hybrid_as_implemented_custom_phi", lambda: hyb_e2e(hyb_impl)),
            ("hybrid_plain_phi_eval", lambda: hyb_e2e(hyb_fast)),
            ("packed_arc1024_h19_graph", arc_e2e),
            ("tf_match1024_h19_graph", lambda: tf_e2e(tf_match)),
            ("tf_strong1024_h19_graph", lambda: tf_e2e(tf_strong)),
        ):
            med, mn, mx = median_ms(fn)
            res[name] = {"median_ms": med, "min_ms": mn, "max_ms": mx,
                         "ms_per_window": med / batch}
        res["batch"] = batch
        res["latency_ratio_hybrid_plain_vs_packed_arc"] = (
            res["hybrid_plain_phi_eval"]["median_ms"] /
            res["packed_arc1024_h19_graph"]["median_ms"])
        res["latency_ratio_hybrid_plain_vs_tf_match"] = (
            res["hybrid_plain_phi_eval"]["median_ms"] /
            res["tf_match1024_h19_graph"]["median_ms"])
        res["latency_ratio_tf_match_vs_packed_arc"] = (
            res["tf_match1024_h19_graph"]["median_ms"] /
            res["packed_arc1024_h19_graph"]["median_ms"])
        rows.append(res)
        print(json.dumps(res, indent=2), flush=True)
    out = {
        "study": "sc_psarc_hybrid_next128_speed_same_session_v1",
        "protocol": "CUDA RTX3080 Laptop GPU FP32, one process back-to-back; median 50 synchronized reps after 5 warmups; e2e encode+forward+decode; batch1 and512.",
        "hybrid_checkpoint": "weights/hyb_next128_psarc_head_k6_w387_p16_s0.pt raw trained weights",
        "baseline_weights": "exact baseline model graphs with deterministic random weights (saved next128 baseline checkpoints unavailable locally); latency depends on shapes/ops not weight values",
        "rows": rows,
        "limits": "Same-session relative latency only; absolute values drift across sessions; no quality claim from synthetic baselines.",
    }
    (HERE / "speed_compare_same_session_next128.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
