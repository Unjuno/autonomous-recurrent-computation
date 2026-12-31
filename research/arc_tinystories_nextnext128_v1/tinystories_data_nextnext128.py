"""Fresh nextnext 128MiB TinyStories V2 train chunk (global bytes256-384MiB): 24MiB train / 32MiB val / 32MiB test.

Source: HuggingFace roneneldan/TinyStories TinyStoriesV2-GPT4-train.txt
(2,227,753,162 bytes). Local gitignored file holds global bytes
268,435,456..402,653,183 (134,217,728 bytes), sha256
0e73be722872036f7a80e7111a9a534e838c281190a9705e12869b17883ef2d6.

Splits within this fresh chunk (disjoint from all earlier 0..256MiB data):
  train offset 0,        25,165,832 bytes -> 25,165,824 windows =6144x4096 updates
  val   offset 67,108,864, 33,554,432 bytes -> 33,554,424 windows; eval subset8192
  test  offset 100,663,296, 33,554,432 bytes -> 33,554,424 windows; eval subset8192
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEXT_PATH = REPO / "research" / "arc_lm" / "data" / "tinystories_v2_train_nextnext128m.txt"
FULL_SHA = "0e73be722872036f7a80e7111a9a534e838c281190a9705e12869b17883ef2d6"
FULL_BYTES = 134217728
CHUNK_GLOBAL_OFFSET = 268435456
TRAIN_OFFSET = 0
TRAIN_CHARS = 25165832
VAL_OFFSET = 67108864
VAL_CHARS = 33554432
TEST_OFFSET = 100663296
TEST_CHARS = 33554432
VOCAB = 16
CTX = 8
BITS = 4
N_EVAL = 8192
DATA_CACHE = {}


def build_token_stream():
    raw = TEXT_PATH.read_bytes()
    if len(raw) != FULL_BYTES or hashlib.sha256(raw).hexdigest() != FULL_SHA:
        raise RuntimeError("TinyStories 128MiB prefix size/sha256 mismatch")
    tr = raw[TRAIN_OFFSET:TRAIN_OFFSET + TRAIN_CHARS]
    va = raw[VAL_OFFSET:VAL_OFFSET + VAL_CHARS]
    te = raw[TEST_OFFSET:TEST_OFFSET + TEST_CHARS]
    freq = {}
    for b in tr:
        freq[b] = freq.get(b, 0) + 1
    top = [int(b) for b, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:15]]
    stoi = {b: i for i, b in enumerate(top)}
    tr_ids = np.array([stoi.get(b, 15) for b in tr], dtype=np.int8)
    va_ids = np.array([stoi.get(b, 15) for b in va], dtype=np.int8)
    te_ids = np.array([stoi.get(b, 15) for b in te], dtype=np.int8)
    sizes = {"train_chars": TRAIN_CHARS, "val_chars": VAL_CHARS, "test_chars": TEST_CHARS}
    return tr_ids, va_ids, te_ids, top, sizes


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
        xs = np.arange(1, 16)
        bits = np.zeros((VOCAB, 15), dtype=np.int64)
        for k in range(4):
            bits ^= (((ids >> k) & 1)[:, None] & ((xs >> k) & 1)[None, :])
        return (2 * bits - 1).astype(np.float64)
    if scheme == "simplex31":
        xs = np.arange(1, 32)
        bits = np.zeros((VOCAB, 31), dtype=np.int64)
        for k in range(4):
            bits ^= (((ids >> k) & 1)[:, None] & ((xs >> k) & 1)[None, :])
        return (2 * bits - 1).astype(np.float64)
    if scheme == "onehot16":
        return (2 * np.eye(VOCAB, dtype=np.int64) - 1).astype(np.float64)
    if scheme == "ecc8_gray4":
        return np.concatenate([codebook("ecc8"), codebook("gray4")], axis=1)
    if scheme == "ecc8_simplex15":
        return np.concatenate([codebook("ecc8"), codebook("simplex15")], axis=1)
    raise ValueError(scheme)


def make_windows(ids, ctx=CTX):
    pos = np.arange(ctx, len(ids))
    x_ids = np.stack([ids[pos - (ctx - j)] for j in range(ctx)], axis=1)
    return x_ids, ids[pos]


def make_eval_windows(ids, ctx=CTX):
    y_len = len(ids) - ctx
    sel = np.linspace(0, y_len - 1, N_EVAL).astype(np.int64)
    x_ids = np.stack([ids[sel + j] for j in range(ctx)], axis=1)
    y_ids = ids[sel + ctx]
    return {"x_ids": x_ids, "y_ids": y_ids}


def get_data():
    if DATA_CACHE:
        return DATA_CACHE
    tr, va, te, top, sizes = build_token_stream()
    tr_x, tr_y = make_windows(tr)
    DATA_CACHE.update({
        "top_chars": top, "sizes": sizes,
        "train": {"x_ids": tr_x, "y_ids": tr_y},
        "val_eval": make_eval_windows(va),
        "test_eval": make_eval_windows(te),
        "n_train_windows": len(tr_y),
        "n_val_windows": len(va) - CTX,
        "n_test_windows": len(te) - CTX,
    })
    return DATA_CACHE


def arc_inputs_from_ids(x_ids, width, truncate_oldest=False):
    n = x_ids.shape[0]
    flat = bits_binary4(x_ids).reshape(n, 32)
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
        out["unigram"][split] = {
            "token_acc": float(np.mean(y == mode)),
            "bpc_smoothed_unigram": float(-np.mean(np.log2(p[y]))),
        }
        out["context8_majority"][split] = _majority(
            d["train"]["x_ids"], ytr, d[split]["x_ids"], y)
    out["unigram"]["mode_token"] = mode
    out["train_counts"] = [int(c) for c in counts]
    return out


def main():
    d = get_data()
    out = {
        "text_path": str(TEXT_PATH), "prefix_sha256": FULL_SHA, "prefix_bytes": FULL_BYTES,
        "chunk_global_offset": CHUNK_GLOBAL_OFFSET,
        "train_offset": TRAIN_OFFSET, "val_offset": VAL_OFFSET, "test_offset": TEST_OFFSET,
        "train_chars": TRAIN_CHARS, "val_chars": VAL_CHARS, "test_chars": TEST_CHARS,
        "top_chars": d["top_chars"], "n_train_windows": d["n_train_windows"],
        "n_val_windows": d["n_val_windows"], "n_test_windows": d["n_test_windows"],
        "n_eval": N_EVAL, "vocab": VOCAB, "context": CTX, "input_bits": BITS,
        "epoch_updates": {"batch2048": 12288, "batch4096": 6144, "batch8192": 3072},
        "baselines": baselines(),
    }
    (HERE / "data_baselines.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
