"""Full 22,502,601-byte TinyStories V2 valid file, 16-symbol full-epoch data.

Source: HuggingFace roneneldan/TinyStories TinyStoriesV2-GPT4-valid.txt
(22,502,601 bytes; sha256 6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d)
local gitignored research/arc_lm/data/tinystories_v2_valid.txt.

Uses the entire file:
  train 20,480,008 -> 20,480,000 context8 windows = 5000 x batch4096 (or
    10000 x batch2048); val 1,000,000 / test 1,022,593 bytes -> 999,992 /
    1,022,585 windows; deterministic eval subsets 8192.
Full epoch = all 20,480,000 windows once (deterministic permutation, no
replacement), 5000 updates at batch4096. Alphabet top15 train bytes + <unk>.
Output codebooks: binary4, gray4, ecc8 RM(1,3), simplex15 [15,4,8], onehot16,
plus concatenated fixed codes ecc8_gray4 (12b) and ecc8_simplex15 (23b).
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEXT_PATH = REPO / "research" / "arc_lm" / "data" / "tinystories_v2_valid.txt"
FULL_SHA = "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d"
TRAIN_CHARS = 20480008
VAL_CHARS = 1000000
TEST_CHARS = 1022593
PREFIX_BYTES = TRAIN_CHARS + VAL_CHARS + TEST_CHARS
VOCAB = 16
CTX = 8
BITS = 4
N_EVAL = 8192
DATA_CACHE = {}


def build_token_stream():
    raw = TEXT_PATH.read_bytes()
    if len(raw) != 22502601 or hashlib.sha256(raw).hexdigest() != FULL_SHA:
        raise RuntimeError("TinyStories file size/sha256 mismatch")
    prefix = raw[:PREFIX_BYTES]
    train_part = prefix[:TRAIN_CHARS]
    val_part = prefix[TRAIN_CHARS:TRAIN_CHARS + VAL_CHARS]
    test_part = prefix[TRAIN_CHARS + VAL_CHARS:]
    freq = {}
    for b in train_part:
        freq[b] = freq.get(b, 0) + 1
    top = [int(b) for b, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
    stoi = {b: i for i, b in enumerate(top)}
    ids = np.array([stoi.get(b, 15) for b in prefix], dtype=np.int8)
    sizes = {"train_chars": TRAIN_CHARS, "val_chars": VAL_CHARS, "test_chars": TEST_CHARS}
    return ids, top, sizes


def bits_binary4(ids):
    ids = np.asarray(ids, dtype=np.int64)
    return (((ids[..., None] >> np.arange(4)) & 1) * 2 - 1).astype(np.float64)


def codebook(scheme):
    ids = np.arange(VOCAB, dtype=np.int64)
    if scheme == "binary4":
        return bits_binary4(ids)
    if scheme == "gray4":
        g = ids ^ (ids >> 1)
        return (((g[..., None] >> np.arange(4)) & 1) * 2 - 1).astype(np.float64)
    if scheme == "ecc8":
        xs = np.arange(8)
        a0, a1, a2, a3 = [(ids >> k) & 1 for k in range(4)]
        bits = a0[:, None] ^ ((a1[:, None] & ((xs >> 0) & 1)[None, :]) ^
                              (a2[:, None] & ((xs >> 1) & 1)[None, :]) ^
                              (a3[:, None] & ((xs >> 2) & 1)[None, :]))
        return (2 * bits - 1).astype(np.float64)
    if scheme == "simplex15":
        # [15,4,8] simplex: codeword a evaluated on all nonzero x in GF(2)^4.
        xs = np.arange(1, 16)
        bits = np.zeros((VOCAB, 15), dtype=np.int64)
        for k in range(4):
            ak = (ids >> k) & 1
            xk = (xs >> k) & 1
            bits ^= (ak[:, None] & xk[None, :])
        return (2 * bits - 1).astype(np.float64)
    if scheme == "onehot16":
        return (2 * np.eye(VOCAB, dtype=np.int64) - 1).astype(np.float64)
    if scheme == "ecc8_gray4":
        return np.concatenate([codebook("ecc8"), codebook("gray4")], axis=1)
    if scheme == "ecc8_simplex15":
        return np.concatenate([codebook("ecc8"), codebook("simplex15")], axis=1)
    raise ValueError(scheme)


def make_windows(ids, ctx=CTX):
    n = len(ids)
    pos = np.arange(ctx, n)
    x_ids = np.stack([ids[pos - (ctx - j)] for j in range(ctx)], axis=1)
    return x_ids, ids[pos]


def get_data():
    if DATA_CACHE:
        return DATA_CACHE
    ids, top, sizes = build_token_stream()
    tr_end = TRAIN_CHARS
    va_end = TRAIN_CHARS + VAL_CHARS
    splits = {}
    for name, arr in (("train", ids[:tr_end]), ("val", ids[tr_end:va_end]), ("test", ids[va_end:])):
        splits[name] = dict(zip(("x_ids", "y_ids"), make_windows(arr)))
    for name in ("val", "test"):
        x_ids, y_ids = splits[name]["x_ids"], splits[name]["y_ids"]
        sel = np.linspace(0, len(y_ids) - 1, N_EVAL).astype(np.int64)
        splits[name + "_eval"] = {"x_ids": x_ids[sel], "y_ids": y_ids[sel]}
    DATA_CACHE.update({
        "top_chars": top, "sizes": sizes,
        "train": splits["train"], "val_eval": splits["val_eval"], "test_eval": splits["test_eval"],
        "n_train_windows": len(splits["train"]["y_ids"]),
        "n_val_windows": len(splits["val"]["y_ids"]),
        "n_test_windows": len(splits["test"]["y_ids"]),
    })
    return DATA_CACHE


def arc_inputs_from_ids(x_ids, width, truncate_oldest=False):
    n = x_ids.shape[0]
    bits = bits_binary4(x_ids)
    flat = bits.reshape(n, 32)
    x = np.zeros((n, width), dtype=np.float64)
    if truncate_oldest:
        flat[:, :16] = 0.0
    x[:, :32] = flat
    return x


def full_epoch_batches(seed, batch, max_updates=None):
    d = get_data()
    n = d["n_train_windows"]
    if n % batch != 0:
        raise ValueError(f"batch {batch} does not divide {n}")
    total = n // batch
    if max_updates is not None and max_updates < total:
        total = max_updates
    perm = np.random.default_rng(seed + 1).permutation(n)
    return perm[: total * batch].reshape(total, batch), total


def _majority(x_tr, y_tr, x_ev, y_ev):
    keys = np.zeros(len(y_tr), dtype=np.int64)
    for j in range(x_tr.shape[1]):
        keys = keys * VOCAB + x_tr[:, j].astype(np.int64)
    counts = np.bincount(y_tr, minlength=VOCAB).astype(np.float64)
    mode = int(np.argmax(counts))
    order = np.lexsort((y_tr, keys))
    ks, ys = keys[order], y_tr[order]
    uniq, starts = np.unique(ks, return_index=True)
    ends = np.r_[starts[1:], len(ks)]
    mapping = {}
    for k, s, e in zip(uniq, starts, ends):
        mapping[int(k)] = int(np.argmax(np.bincount(ys[s:e], minlength=VOCAB)))
    kk = np.zeros(len(y_ev), dtype=np.int64)
    for j in range(x_ev.shape[1]):
        kk = kk * VOCAB + x_ev[:, j].astype(np.int64)
    pred = np.array([mapping.get(int(k), mode) for k in kk], dtype=np.int64)
    seen = np.array([int(k) in mapping for k in kk])
    return {"n_contexts_seen": len(mapping), "token_acc": float(np.mean(pred == y_ev)),
            "seen_fraction": float(np.mean(seen)),
            "seen_token_acc": float(np.mean(pred[seen] == y_ev[seen])) if seen.any() else None}


def baselines():
    d = get_data()
    ytr = d["train"]["y_ids"]
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + VOCAB)
    mode = int(np.argmax(counts))
    out = {"unigram": {}, "context8_majority": {}}
    for split in ("val_eval", "test_eval"):
        y = d[split]["y_ids"]
        out["unigram"][split] = {"token_acc": float(np.mean(y == mode)),
                                 "bpc_smoothed_unigram": float(-np.mean(np.log2(p[y])))}
        out["context8_majority"][split] = _majority(d["train"]["x_ids"], ytr,
                                                    d[split]["x_ids"], y)
    out["unigram"]["mode_token"] = mode
    out["train_counts"] = [int(c) for c in counts]
    return out


def main():
    d = get_data()
    out = {
        "text_path": str(TEXT_PATH), "full_sha256": FULL_SHA, "prefix_bytes": PREFIX_BYTES,
        "train_chars": TRAIN_CHARS, "val_chars": VAL_CHARS, "test_chars": TEST_CHARS,
        "top_chars": d["top_chars"], "n_train_windows": d["n_train_windows"],
        "n_val_windows": d["n_val_windows"], "n_test_windows": d["n_test_windows"],
        "n_eval": N_EVAL, "vocab": VOCAB, "context": CTX, "input_bits": BITS,
        "epoch_updates": {"batch1024": 20000, "batch2048": 10000, "batch4096": 5000},
        "codebook_shapes": {s: codebook(s).shape[1]
                            for s in ("binary4", "gray4", "ecc8", "simplex15", "onehot16",
                                      "ecc8_gray4", "ecc8_simplex15")},
        "baselines": baselines(),
    }
    (HERE / "data_baselines.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
