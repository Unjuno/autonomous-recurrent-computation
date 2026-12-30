"""Deterministic 16-symbol TinyShakespeare context-8 quasi-language data.

Same token stream/vocabulary as arc_quasi_language_v1 (top15 chars + <unk>),
context length 8 -> next symbol. Fixed 4-bit binary code per token, so ARC
input has 8*4 = 32 bipolar bits in initial coords 0..31. Deterministic
evaluation subsets of 8192 held-out windows; unigram and context8-majority
baselines (full train and matched 320k sampled windows) are computed.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEXT_PATH = REPO / "research" / "arc_lm" / "data" / "tinyshakespeare.txt"
VOCAB = 16
BITS = 4
CTX = 8
N_EVAL = 8192
MATCH_WINDOWS = 10000 * 32
DATA_CACHE = {}


def build_token_stream():
    text = TEXT_PATH.read_text(encoding="utf-8")
    n = len(text)
    n_va = int(n * 0.05)
    n_te = int(n * 0.05)
    train_text = text[: n - n_va - n_te]
    freq = {}
    for ch in train_text:
        freq[ch] = freq.get(ch, 0) + 1
    top = [c for c, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
    stoi = {ch: i for i, ch in enumerate(top)}
    ids = np.array([stoi.get(ch, 15) for ch in text], dtype=np.int8)
    return ids, top, {"train_chars": len(train_text), "val_chars": n_va, "test_chars": n_te}


def bits_for_ids(ids):
    ids = np.asarray(ids, dtype=np.int64)
    return 2.0 * ((ids[..., None] >> np.arange(BITS)) & 1).astype(np.float64) - 1.0


def make_windows(ids, ctx=CTX):
    n = len(ids)
    pos = np.arange(ctx, n)
    x_ids = np.stack([ids[pos - (ctx - j)] for j in range(ctx)], axis=1)
    y_ids = ids[pos]
    return x_ids, y_ids


def get_data():
    if DATA_CACHE:
        return DATA_CACHE
    ids, top, sizes = build_token_stream()
    n = len(ids)
    n_va = int(n * 0.05)
    n_te = int(n * 0.05)
    tr_end = n - n_va - n_te
    va_end = n - n_te
    splits = {}
    for name, arr in (("train", ids[:tr_end]), ("val", ids[tr_end:va_end]), ("test", ids[va_end:])):
        x_ids, y_ids = make_windows(arr)
        splits[name] = {"x_ids": x_ids, "y_ids": y_ids}
    for name in ("val", "test"):
        x_ids, y_ids = splits[name]["x_ids"], splits[name]["y_ids"]
        if len(y_ids) > N_EVAL:
            sel = np.linspace(0, len(y_ids) - 1, N_EVAL).astype(np.int64)
            splits[name + "_eval"] = {"x_ids": x_ids[sel], "y_ids": y_ids[sel]}
        else:
            splits[name + "_eval"] = {"x_ids": x_ids, "y_ids": y_ids}
    DATA_CACHE.update({
        "top_chars": top, "sizes": sizes,
        "train": splits["train"],
        "val_eval": splits["val_eval"], "test_eval": splits["test_eval"],
        "n_train_windows": len(splits["train"]["y_ids"]),
        "n_val_windows": len(splits["val"]["y_ids"]),
        "n_test_windows": len(splits["test"]["y_ids"]),
    })
    return DATA_CACHE


def arc_inputs_from_ids(x_ids, width, truncate_first_half=False):
    n = x_ids.shape[0]
    bits = bits_for_ids(x_ids)  # (n,8,4)
    x = np.zeros((n, width), dtype=np.float64)
    flat = bits.reshape(n, CTX * BITS)
    if truncate_first_half:
        flat[:, : CTX * BITS // 2] = 0.0
    x[:, : CTX * BITS] = flat
    return x


def arc_targets_from_ids(y_ids):
    return bits_for_ids(y_ids)


def context_majority_baseline(indices=None):
    d = get_data()
    x_ids = d["train"]["x_ids"].astype(np.int64)
    y_ids = d["train"]["y_ids"].astype(np.int64)
    if indices is not None:
        x_ids = x_ids[indices]
        y_ids = y_ids[indices]
    keys = np.zeros(len(y_ids), dtype=np.int64)
    for j in range(x_ids.shape[1]):
        keys = keys * VOCAB + x_ids[:, j]
    ytr = d["train"]["y_ids"]
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    unigram_mode = int(np.argmax(counts))
    mapping = {}
    order = np.lexsort((y_ids, keys))
    ks = keys[order]
    ys = y_ids[order]
    uniq, starts = np.unique(ks, return_index=True)
    ends = np.r_[starts[1:], len(ks)]
    for k, s, e in zip(uniq, starts, ends):
        mapping[int(k)] = int(np.argmax(np.bincount(ys[s:e], minlength=VOCAB)))
    out = {"n_contexts_seen": len(mapping), "n_train_windows_used": int(len(y_ids))}
    for split in ("val_eval", "test_eval"):
        xs = d[split]["x_ids"].astype(np.int64)
        ys = d[split]["y_ids"]
        k = np.zeros(len(ys), dtype=np.int64)
        for j in range(xs.shape[1]):
            k = k * VOCAB + xs[:, j]
        pred = np.array([mapping.get(int(z), unigram_mode) for z in k], dtype=np.int64)
        seen = np.array([int(z) in mapping for z in k])
        out[split] = {
            "token_acc": float(np.mean(pred == ys)),
            "seen_fraction": float(np.mean(seen)),
            "seen_token_acc": float(np.mean(pred[seen] == ys[seen])) if seen.any() else None,
        }
    return out


def unigram_baseline():
    d = get_data()
    ytr = d["train"]["y_ids"]
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + VOCAB)
    mode = int(np.argmax(counts))
    out = {}
    for split in ("val_eval", "test_eval"):
        y = d[split]["y_ids"]
        out[split] = {"token_acc": float(np.mean(y == mode)),
                      "bpc_smoothed_unigram": float(-np.mean(np.log2(p[y])))}
    out["mode_token"] = mode
    return out


def main():
    d = get_data()
    out = {
        "text_path": str(TEXT_PATH), "top_chars": d["top_chars"], "sizes": d["sizes"],
        "n_train_windows": d["n_train_windows"], "n_val_windows": d["n_val_windows"],
        "n_test_windows": d["n_test_windows"], "n_eval": N_EVAL,
        "vocab": VOCAB, "bits": BITS, "context": CTX,
        "unigram": unigram_baseline(),
        "context8_majority": context_majority_baseline(),
        "context8_majority_matched_320k_seed1": context_majority_baseline(
            np.random.default_rng(1).integers(0, d["n_train_windows"], MATCH_WINDOWS)),
    }
    (HERE / "language_baselines_ctx8.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
