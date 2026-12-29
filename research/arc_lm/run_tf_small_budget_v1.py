"""Small budget-compliant Transformer baselines (derived) on 20MB enwik8 bytes.

Same data/batch16/seq64/lr cosine? TF uses constant AdamW lr1e-3 (same as tuned TF bytes baseline)
and evaluates at seq64. Params and MAC/token (ctx64) are checked <= target budgets.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from arc_lm_v1 import TFTeacher, batched, bpc, evaluate
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

CONFIGS = [
    ("tf_d128_L1_ff256", dict(d=128, heads=4, layers=1, ff=256, lr=0.001, steps=2000)),
    ("tf_d96_L2_ff192", dict(d=96, heads=4, layers=2, ff=192, lr=0.001, steps=2000)),
    ("tf_d128_L1_ff320", dict(d=128, heads=4, layers=1, ff=320, lr=0.001, steps=2000)),
    ("tf_d112_L2_ff224", dict(d=112, heads=4, layers=2, ff=224, lr=0.001, steps=2000)),
]


def tf_mac(d, layers, ff, ctx=64, vocab=256):
    per_layer = 4 * d * d + 2 * ctx * d + 2 * d * ff
    return layers * per_layer + d * vocab


def main():
    device = torch.device("cuda")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    batch, seq = 16, 64
    for name, kw in CONFIGS:
        tag = f"tf_small_budget_v1_{name}"
        out = RESULTS / f"{tag}.json"
        if out.exists() and json.loads(out.read_text(encoding="utf-8")).get("val_bpc") is not None:
            continue
        torch.manual_seed(0)
        m = TFTeacher(256, d=kw["d"], heads=kw["heads"], layers=kw["layers"],
                      ff=kw["ff"], ctx=seq).to(device)
        params = m.params()
        mac = tf_mac(kw["d"], kw["layers"], kw["ff"], seq)
        assert params <= 298368 and mac <= 294912, (name, params, mac)
        opt = torch.optim.AdamW(m.parameters(), lr=kw["lr"], weight_decay=0.01)
        rng = torch.Generator().manual_seed(1)
        t0 = time.time()
        print(f"=== {name} start params={params} mac={mac} ===", flush=True)
        for step in range(kw["steps"]):
            x, y = batched(data["train"], batch, seq, rng, device)
            loss = F.cross_entropy(m(x).reshape(-1, 256), y.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            if (step + 1) % 500 == 0 or step == 0:
                print(f"step {step+1}/{kw['steps']} ce {float(loss):.4f}", flush=True)
        va = evaluate(m, data["val"], batch, seq, device)
        te = evaluate(m, data["test"], batch, seq, device)
        rec = {"study": "tf_small_budget_v1", "name": name, "tag": tag, **kw,
               "params": params, "mac_per_token_approx": mac,
               "within_target_params": bool(params <= 298368),
               "within_target_mac": bool(mac <= 294912),
               "batch": batch, "seq": seq, "ctx": seq,
               "val_bpc": bpc(va), "test_bpc": bpc(te),
               "val_ce": va, "test_ce": te,
               "wall_seconds": time.time() - t0, "device": str(device),
               "limits": "Small budget-compliant Transformer baseline (derived); single seed; AdamW lr1e-3 constant; 2k steps; NOT Original ARC."}
        out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"=== {name} done val={rec['val_bpc']:.4f} test={rec['test_bpc']:.4f} wall={rec['wall_seconds']:.0f}s ===", flush=True)


if __name__ == "__main__":
    main()
