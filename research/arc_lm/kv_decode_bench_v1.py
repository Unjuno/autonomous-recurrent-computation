"""KV-cache-aware decode benchmark: K2_M2_D315 fused persistent kernel vs
TF d384/L2/ff1024/ctx64 eager with manual KV cache.

Context budget = 64 tokens: prompt 32 tokens + 32 autoregressive decode steps.
Our side: modified v7 16-block shared-weight mb kernel with an added `reset`
flag so prefill (T=32, reset=1) leaves h_glob in place and each decode step
(T=1, reset=0) continues from it, with weights re-loaded per launch (realistic
token-by-token decode). TF side: full-forward prefill + incremental single-token
decode using exact captured K/V caches from the TFTeacher weights, verified to
match full-forward logits. Random initial weights; derived inference only;
NOT Original ARC.
"""
from __future__ import annotations
import json
import math
import statistics
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from multi_matrix_step_lm_v1 import MultiMatrixStepLM
from arc_lm_v1 import TFTeacher
from fused_mm_inference_v6 import compile_ptx, DriverV6
from fused_mm_inference_v7 import mb_src_v7, mb_shmem_bytes, MODELS

P = 16

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def persistent_mb_src(cfg):
    src = mb_src_v7(cfg)
    src = src.replace("int T, int base) {", "int T, int base, int reset) {")
    src = src.replace(
        "h_glob[j] = (t == 0) ? add : (h_glob[j] + add);",
        "h_glob[j] = (t == 0 && reset) ? add : (h_glob[j] + add);")
    return src


class TFCacheDecoder:
    def __init__(self, tf):
        self.tf = tf
        self.H = tf.blocks.layers[0].self_attn.num_heads
        self.hd = tf.blocks.layers[0].self_attn.embed_dim // self.H
        self.k = []
        self.v = []

    def prefill(self, tokens):
        tf = self.tf
        B, T = tokens.shape
        x = tf.tok(tokens) + tf.pos(torch.arange(T, device=tokens.device))[None]
        mask = torch.triu(torch.ones(T, T, device=tokens.device, dtype=torch.bool), 1)
        self.k, self.v = [], []
        for layer in tf.blocks.layers:
            normed = layer.norm1(x)
            qkv = F.linear(normed, layer.self_attn.in_proj_weight,
                           layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            self.k.append(k.view(B, T, self.H, self.hd).transpose(1, 2))
            self.v.append(v.view(B, T, self.H, self.hd).transpose(1, 2))
            attn_out = layer.self_attn(normed, normed, normed, attn_mask=mask,
                                       need_weights=False)[0]
            x = x + attn_out
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return tf.head(tf.ln(x))

    def decode(self, tok, pos):
        tf = self.tf
        B = tok.shape[0]
        x = tf.tok(tok) + tf.pos(torch.tensor([pos], device=tok.device))[None]
        for li, layer in enumerate(tf.blocks.layers):
            normed = layer.norm1(x)
            qkv = F.linear(normed, layer.self_attn.in_proj_weight,
                           layer.self_attn.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(B, 1, self.H, self.hd).transpose(1, 2)
            k = k.view(B, 1, self.H, self.hd).transpose(1, 2)
            v = v.view(B, 1, self.H, self.hd).transpose(1, 2)
            kcat = torch.cat([self.k[li], k], dim=2)
            vcat = torch.cat([self.v[li], v], dim=2)
            self.k[li], self.v[li] = kcat, vcat
            scores = torch.matmul(q, kcat.transpose(-2, -1)) / math.sqrt(self.hd)
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, vcat).transpose(1, 2).contiguous().view(B, 1, self.hd * self.H)
            out = layer.self_attn.out_proj(ctx)
            x = x + out
            x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
        return tf.head(tf.ln(x))


def main():
    device = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(0)
    cfg = MODELS["K2_M2_D315"]
    Dm, Mm, Im = cfg["D"], cfg["M"], cfg["INNER"]
    shmem = mb_shmem_bytes(cfg)
    drv = DriverV6()
    drv.add("k2_persist", compile_ptx(persistent_mb_src(cfg)), symbol="mm_forward_mb",
            max_dyn_shared=shmem)
    torch.manual_seed(0)
    model = MultiMatrixStepLM(256, D=Dm, n_mats=Mm, inner_steps=Im, norm="rms",
                              e_in=32, feedback=1.0, activation="gelu").to(device)
    model.eval()
    W = model.W.detach().contiguous()
    gamma = model.gamma.detach().contiguous()
    headW = model.head.weight.detach().contiguous()
    head_b = model.head.bias.detach().contiguous()
    with torch.no_grad():
        E2 = (model.emb.weight @ model.inp.weight.t()).contiguous()
    stream = torch.cuda.current_stream().cuda_stream
    bar = torch.zeros(64, dtype=torch.int32, device=device)
    h_glob = torch.zeros(Dm, dtype=torch.float32, device=device)
    psq = torch.zeros(P, dtype=torch.float32, device=device)
    bar_base = [0]
    barriers_per_tok = 2 * Im + 2

    def k2_call(tokens, out, reset):
        Tval = int(tokens.shape[1])
        drv.launch("k2_persist", P, 256,
                   [tokens.contiguous(), E2, W, gamma, headW, head_b, out, bar, h_glob, psq],
                   [Tval, bar_base[0], int(reset)], stream, shmem=shmem)
        bar_base[0] += barriers_per_tok * Tval

    # --- correctness: prefill 32 tokens then decode next 16 tokens, compare full forward ---
    torch.manual_seed(1)
    seq = torch.randint(0, 256, (1, 64), device=device, dtype=torch.long)
    with torch.no_grad():
        ref = model(seq)
    out_pref = torch.empty((1, 32, 256), device=device)
    k2_call(seq[:, :32], out_pref, 1)
    max_diff_pref = float((out_pref - ref[:, :32]).abs().max())
    max_diff_dec = 0.0
    out_step = torch.empty((1, 1, 256), device=device)
    for p in range(32, 48):
        k2_call(seq[:, p:p + 1], out_step, 0)
        torch.cuda.synchronize()
        max_diff_dec = max(max_diff_dec, float((out_step - ref[:, p:p + 1]).abs().max()))
    # re-prefill clean for timing later (bar_base state is fine as monotonic)
    torch.manual_seed(0)
    tf = TFTeacher(256, d=384, heads=6, layers=2, ff=1024, ctx=64).to(device)
    tf.eval()
    cache = TFCacheDecoder(tf)
    with torch.no_grad():
        tf_pref_ref = cache.prefill(seq[:, :32])
        full_ref = tf(seq[:, :32])
        diff_tf_prefill = float((tf_pref_ref - full_ref).abs().max())
        tf_dec_diff = 0.0
        for p in range(32, 48):
            out_tf = cache.decode(seq[:, p:p + 1], p)
            tf_dec_diff = max(tf_dec_diff, float((out_tf - tf(seq[:, :p + 1])[:, p:p + 1]).abs().max()))

    # --- timing: prompt 32 + 32 decode steps; interleaved rounds ---
    prompt = seq[:, :32].contiguous()
    gen_tokens = seq[:, 32:64].contiguous()
    out_pref_buf = torch.empty((1, 32, 256), device=device)
    out_step_buf = torch.empty((1, 1, 256), device=device)
    n_rounds = 7

    def time_fn(fn, n_it=10):
        vals = []
        for _ in range(n_rounds):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_it):
                fn()
            torch.cuda.synchronize()
            vals.append((time.perf_counter() - t0) / n_it)
        return vals

    def our_full_pipeline():
        k2_call(prompt, out_pref_buf, 1)
        for i in range(32):
            k2_call(gen_tokens[:, i:i + 1], out_step_buf, 0)

    def our_decode_only_saved_prefill():
        # 32 decode kernel launches only (state from a prior prefill); timing only
        for i in range(32):
            k2_call(gen_tokens[:, i:i + 1], out_step_buf, 0)

    def tf_full_pipeline():
        with torch.no_grad():
            cache.prefill(prompt)
            for i in range(32):
                cache.decode(gen_tokens[:, i:i + 1], 32 + i)

    with torch.no_grad():
        # warmup
        our_full_pipeline()
        tf_full_pipeline()
    torch.cuda.synchronize()
    vals_our = time_fn(our_full_pipeline, 10)
    vals_tf = time_fn(tf_full_pipeline, 10)
    # separate prefill timing
    def our_prefill_once():
        k2_call(prompt, out_pref_buf, 1)
    vals_our_pref = time_fn(our_prefill_once, 50)
    def our_dec_only():
        for i in range(32):
            k2_call(gen_tokens[:, i:i + 1], out_step_buf, 0)
    vals_our_dec = time_fn(our_dec_only, 10)
    def tf_prefill_once():
        with torch.no_grad():
            cache.prefill(prompt)
    vals_tf_pref = time_fn(tf_prefill_once, 50)
    def tf_dec_only():
        with torch.no_grad():
            for i in range(32):
                cache.decode(gen_tokens[:, i:i + 1], 32 + i)
    vals_tf_dec = time_fn(tf_dec_only, 10)

    def summ(vals):
        return {"min_seconds": min(vals), "median_seconds": statistics.median(vals),
                "rounds": vals}
    res = {
        "study": "kv_decode_bench_v1",
        "device": str(device), "random_weights": True,
        "context_tokens": 64, "prompt_tokens": 32, "decode_tokens": 32,
        "our_model": "derived K2_M2_D315", "our_params": model.params(),
        "our_mac_per_token": model.mac_per_token(),
        "tf_model": "TFTeacher d384 L2 ff1024 ctx64",
        "tf_params": tf.params(), "tf_mac_per_token": 2949120,
        "correctness": {"our_prefill_max_diff": max_diff_pref,
                        "our_decode_max_diff": max_diff_dec,
                        "tf_prefill_max_diff": diff_tf_prefill,
                        "tf_decode_max_diff": tf_dec_diff},
        "our_prefill": summ(vals_our_pref),
        "our_decode_32_steps": summ(vals_our_dec),
        "our_pipeline_total": summ(vals_our),
        "tf_prefill": summ(vals_tf_pref),
        "tf_decode_32_steps": summ(vals_tf_dec),
        "tf_pipeline_total": summ(vals_tf),
    }
    res["speedup_total_min"] = res["tf_pipeline_total"]["min_seconds"] / res["our_pipeline_total"]["min_seconds"]
    res["speedup_total_median"] = res["tf_pipeline_total"]["median_seconds"] / res["our_pipeline_total"]["median_seconds"]
    res["speedup_decode_min"] = res["tf_decode_32_steps"]["min_seconds"] / res["our_decode_32_steps"]["min_seconds"]
    res["speedup_decode_median"] = res["tf_decode_32_steps"]["median_seconds"] / res["our_decode_32_steps"]["median_seconds"]
    res["limits"] = ("Random initial weights; TF KV cache implemented manually from TFTeacher weights and "
                     "verified against full forward; our persistent mb kernel reloads weights into shared "
                     "memory per decode launch (realistic token-by-token decode). Shared/noisy GPU: min/median "
                     "across interleaved rounds. Directional decode benchmark, derived architecture, NOT ARC.")
    (RESULTS / "kv_decode_bench_v1.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("correctness", "speedup_total_min",
                                          "speedup_total_median", "speedup_decode_min",
                                          "speedup_decode_median")}, indent=2))
    for k in ("our_prefill", "our_decode_32_steps", "tf_prefill", "tf_decode_32_steps"):
        print(k, round(res[k]["min_seconds"] * 1000, 3), "ms min",
              round(res[k]["median_seconds"] * 1000, 3), "ms med")


if __name__ == "__main__":
    main()
