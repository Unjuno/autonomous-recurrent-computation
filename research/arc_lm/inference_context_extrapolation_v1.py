"""Train best input-bottleneck model at seq64, save checkpoint, evaluate longer contexts.

Demonstrates context-length extrapolation beyond training context (no positional
embeddings, fixed-size recurrent state, no KV cache). Also records that the
TF baseline with learned absolute positions (ctx=64) fails on seq>64 without
retraining/position changes.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import torch

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from fast_graph_train_v1 import train_model_fast
from arc_lm_v1 import bpc, evaluate, TFTeacher
from arc_step_lm_bytes_v1 import load_bytes

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CKPT = Path(r"C:\Users\junny\AppData\Local\Temp\opencode\mm_inbot_ckpt_e32_D266_10k.pt")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = load_bytes(HERE / "data" / "enwik8_20m.txt")
    cfg = dict(D=266, e_in=32, n_mats=3, inner=3, steps=10000, seq=64, batch=16,
               lr=0.003, lr_min=0.0003, seed=0, norm="rms", feedback=1.0,
               activation="gelu", clip=1.0, ema_decay=0.99, weight_decay=0.0)
    t0 = time.time()
    if CKPT.exists():
        torch.manual_seed(cfg["seed"])
        model = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
        model.load_state_dict(torch.load(CKPT, map_location=device))
        train_wall = None
        print("loaded checkpoint", flush=True)
    else:
        torch.manual_seed(cfg["seed"])
        model = MultiMatrixStepLM(data["vocab"], D=cfg["D"], n_mats=cfg["n_mats"],
                                  inner_steps=cfg["inner"], norm=cfg["norm"],
                                  seed=cfg["seed"], feedback=cfg["feedback"],
                                  activation=cfg["activation"], e_in=cfg["e_in"]).to(device)
        model = train_model_fast(model, data, cfg["steps"], device, lr=cfg["lr"],
                                 lr_min=cfg["lr_min"], batch=cfg["batch"], seq=cfg["seq"],
                                 seed=cfg["seed"], clip=cfg["clip"], verbose=True,
                                 log_every=2000, weight_decay=cfg["weight_decay"],
                                 ema_decay=cfg["ema_decay"])
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CKPT)
        train_wall = time.time() - t0
        print(f"saved checkpoint {CKPT} ({CKPT.stat().st_size} bytes)", flush=True)

    model.eval()
    res = {
        "study": "inference_context_extrapolation_v1",
        "trained_seq": 64,
        "train_steps": cfg["steps"],
        "train_wall_seconds": train_wall,
        "checkpoint": str(CKPT),
        "params": model.params(),
        "mac_per_token_approx": model.mac_per_token(),
        "fixed_state_floats": cfg["D"],
        "context_eval": {},
    }
    for seq in (16, 32, 64, 128, 256, 512):
        t1 = time.time()
        va = evaluate(model, data["val"], batch=16, seq=seq, device=device, batches=32)
        te = evaluate(model, data["test"], batch=16, seq=seq, device=device, batches=32)
        res["context_eval"][str(seq)] = {
            "val_bpc": bpc(va), "test_bpc": bpc(te),
            "val_ce": va, "test_ce": te, "eval_wall_seconds": time.time() - t1,
        }
        print(f"seq={seq}: val={bpc(va):.4f} test={bpc(te):.4f} wall={time.time()-t1:.1f}s", flush=True)

    # TFTeacher trained/defined with ctx=64 cannot process >64 positions
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    tf_error = None
    try:
        with torch.no_grad():
            tf(torch.randint(0, 256, (1, 128), device=device))
    except Exception as exc:
        tf_error = repr(exc)
    res["tf_ctx64_seq128_error"] = tf_error
    res["limits"] = ("Derived recurrent architecture trained/evaluated on 20MB enwik8 byte split, "
                     "single seed. Longer-context evaluation uses the same fixed state size and "
                     "per-token MAC (no KV cache/positional embeddings). TF baseline has learned "
                     "absolute positions up to ctx=64 and fails on seq>64 without modification.")
    (RESULTS / "inference_context_extrapolation_v1.json").write_text(
        json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2)[:1500])


if __name__ == "__main__":
    main()
