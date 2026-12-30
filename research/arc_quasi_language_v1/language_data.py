"""Deterministic 16-symbol TinyShakespeare quasi-language data + baselines.

Character stream from research/arc_lm/data/tinyshakespeare.txt (public-domain
TinyShakespeare). Split 90/5/5 contiguous. Vocabulary = 15 most frequent
characters in the train split + one <unk> symbol (id 15). Context = 4 tokens;
target = next token. Fixed 4-bit binary code per token for Original ARC's
fixed scalar readout bits (no learned embedding/head).

Also computes simple unigram and context-4 non-neural baselines.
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
CTX = 4
N_EVAL = 8192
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
    assert len(top) == 15
    stoi = {ch: i for i, ch in enumerate(top)}
    ids = np.array([stoi.get(ch, 15) for ch in text], dtype=np.int8)
    return ids, top, {"train_chars": len(train_text), "val_chars": n_va, "test_chars": n_te}


def bits_for_ids(ids):
    """Return bipolar 4-bit codes (raw bits first, LSB-first) shape (...,4)."""
    ids = np.asarray(ids, dtype=np.int64)
    return 2.0 * ((ids[..., None] >> np.arange(BITS)) & 1).astype(np.float64) - 1.0


def make_windows(ids, ctx=CTX):
    n = len(ids)
    pos = np.arange(ctx, n)
    x_ids = np.stack([ids[pos - (ctx - j)] for j in range(ctx)], axis=1)  # oldest..newest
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
    train_ids = ids[:tr_end]
    val_ids = ids[tr_end:va_end]
    test_ids = ids[va_end:]
    splits = {}
    for name, arr in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        x_ids, y_ids = make_windows(arr)
        splits[name] = {"x_ids": x_ids, "y_ids": y_ids}
    # Deterministic evenly spaced evaluation subsets.
    for name in ("val", "test"):
        x_ids, y_ids = splits[name]["x_ids"], splits[name]["y_ids"]
        if len(y_ids) > N_EVAL:
            sel = np.linspace(0, len(y_ids) - 1, N_EVAL).astype(np.int64)
            splits[name + "_eval"] = {"x_ids": x_ids[sel], "y_ids": y_ids[sel]}
        else:
            splits[name + "_eval"] = {"x_ids": x_ids, "y_ids": y_ids}
    DATA_CACHE.update({
        "top_chars": top,
        "sizes": sizes,
        "train": splits["train"],
        "val_eval": splits["val_eval"],
        "test_eval": splits["test_eval"],
        "n_train_windows": len(splits["train"]["y_ids"]),
        "n_val_windows": len(splits["val"]["y_ids"]),
        "n_test_windows": len(splits["test"]["y_ids"]),
    })
    return DATA_CACHE


def arc_inputs_from_ids(x_ids, width):
    """Flatten 4 tokens' 4-bit codes to 16 bipolar coords, pad zeros to width."""
    n = x_ids.shape[0]
    bits = bits_for_ids(x_ids)  # (n,4ctx,4bits)
    x = np.zeros((n, width), dtype=np.float64)
    x[:, :16] = bits.reshape(n, 16)
    return x


def arc_targets_from_ids(y_ids):
    return bits_for_ids(y_ids)  # (n,4)


def unigram_baseline():
    d = get_data()
    ytr = d["train"]["y_ids"]
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    p = (counts + 1.0) / (counts.sum() + VOCAB)
    mode = int(np.argmax(counts))
    out = {}
    for split in ("val_eval", "test_eval"):
        y = d[split]["y_ids"]
        out[split] = {
            "token_acc": float(np.mean(y == mode)),
            "bpc_smoothed_unigram": float(-np.mean(np.log2(p[y]))),
        }
    out["mode_token"] = mode
    out["train_counts"] = [int(c) for c in counts]
    return out


def context4_majority_baseline(indices=None):
    d = get_data()
    x_ids = d["train"]["x_ids"].astype(np.int64)
    y_ids = d["train"]["y_ids"].astype(np.int64)
    if indices is not None:
        x_ids = x_ids[indices]
        y_ids = y_ids[indices]
    keys = (((x_ids[:, 0] * VOCAB + x_ids[:, 1]) * VOCAB + x_ids[:, 2]) * VOCAB
            + x_ids[:, 3])
    ytr = d["train"]["y_ids"]
    counts = np.bincount(ytr, minlength=VOCAB).astype(np.float64)
    unigram_mode = int(np.argmax(counts))
    # Build map key -> majority target; ties choose smallest id.
    order = np.lexsort((y_ids, keys))
    ks = keys[order]
    ys = y_ids[order]
    uniq, starts = np.unique(ks, return_index=True)
    ends = np.r_[starts[1:], len(ks)]
    mapping = {}
    for k, st, en in zip(uniq, starts, ends):
        vals = ys[st:en]
        bc = np.bincount(vals, minlength=VOCAB)
        mapping[int(k)] = int(np.argmax(bc))
    out = {"n_contexts_seen": len(mapping), "n_train_windows_used": int(len(y_ids))}
    for split in ("val_eval", "test_eval"):
        xs = d[split]["x_ids"].astype(np.int64)
        ys = d[split]["y_ids"]
        k = (((xs[:, 0] * VOCAB + xs[:, 1]) * VOCAB + xs[:, 2]) * VOCAB + xs[:, 3])
        pred = np.array([mapping.get(int(z), unigram_mode) for z in k], dtype=np.int64)
        out[split] = {
            "token_acc": float(np.mean(pred == ys)),
            "seen_fraction": float(np.mean([int(z) in mapping for z in k])),
            "seen_token_acc": float(np.mean(pred == ys)) if len(ys) else 0.0,
        }
        seen_mask = np.array([int(z) in mapping for z in k])
        out[split]["seen_only_acc"] = float(np.mean(pred[seen_mask] == ys[seen_mask])) if seen_mask.any() else None
    return out


def main():
    d = get_data()
    out = {
        "text_path": str(TEXT_PATH),
        "top_chars": d["top_chars"],
        "sizes": d["sizes"],
        "n_train_windows": d["n_train_windows"],
        "n_val_windows": d["n_val_windows"],
        "n_test_windows": d["n_test_windows"],
        "n_eval": N_EVAL,
        "vocab": VOCAB,
        "bits": BITS,
        "context": CTX,
        "unigram": unigram_baseline(),
        "context4_majority": context4_majority_baseline(),
        "context4_majority_matched_192k_seed0": context4_majority_baseline(
            np.random.default_rng(1).integers(0, d["n_train_windows"], 6000 * 32)),
    }
    (HERE / "language_baselines.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
