"""Item 06: distill a compliant A2 teacher into a rank-16 student."""
import json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
AOS = REPO / "research" / "adaptive_self_organization"
sys.path.insert(0, str(AOS)); sys.path.insert(0, str(ROOT))
from src.model_kernel_v1 import forward, loss_grad  # noqa: E402
import arc_lang_compliant_v11 as V  # noqa: E402

BITS, RANK, BUDGET_T, BUDGET_S, BATCH, SEED = 10, 16, 3000, 3000, 32, 0
d = V.load_ids(); vocab = d["vocab"]; N = vocab * 4
V.N_BITS = BITS
freq = np.bincount(d["train"], minlength=vocab).astype(float)
code = V.codes(vocab, "maxmin", freq)
xtr, ytr = V.make_pairs(d["train"], vocab, 4)
xva, yva = V.make_pairs(d["val"], vocab, 4)
times, ones = np.arange(BITS), np.ones(BITS)


def metrics(w, c):
    pred = forward(xva, w, c, BITS, "A2")
    d2 = ((pred[:, None, :] - code[None]) ** 2).sum(-1)
    tok = np.argmin(d2, 1)
    lg = -d2; lg -= lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    return {"token_acc": float(np.mean(tok == yva)),
            "bpc": float(-np.mean(lp[np.arange(len(yva)), yva]) / math.log(2))}


tp = {"w": V.initial_w(N, SEED), "c": np.zeros((N, 8))}
opt = V.Adam(1e-3); rng = np.random.default_rng(SEED + 1)
for step in range(BUDGET_T):
    idx = rng.integers(0, len(xtr), BATCH)
    pred = forward(xtr[idx], tp["w"], tp["c"], BITS, "A2")
    d2 = ((pred[:, None, :] - code[None]) ** 2).sum(-1)
    lg = -d2; lg -= lg.max(1, keepdims=True)
    lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
    oh = np.zeros_like(lp); oh[np.arange(len(idx)), ytr[idx]] = 1.0
    dpred = ((oh - np.exp(lp))[:, None, :] * (pred[:, :, None] - code.T[None])).sum(-1) / (len(idx) * 0.5)
    y_eff = pred - dpred * (len(idx) * BITS) / 2.0
    _l, gw, gc = loss_grad(xtr[idx], y_eff, tp["w"], tp["c"], BITS, times, ones, "A2", compute_grad_c=True)
    gn = math.sqrt(float((gw * gw).sum() + (gc * gc).sum())); sc = min(1.0, 1 / max(gn, 1e-12))
    opt.step(tp, {"w": gw * sc, "c": gc * sc})
    if (step + 1) % 1000 == 0:
        print("teacher", step + 1, flush=True)
np.savez_compressed(ROOT / "checkpoints" / "item06_teacher.npz", w=tp["w"], c=tp["c"])
tm = metrics(tp["w"], tp["c"])

sp = {"U": V.initial_w(N, SEED + 3)[:, :RANK].copy(), "V": V.initial_w(N, SEED + 5)[:, :RANK].copy(), "c": np.zeros((N, 8))}
opt = V.Adam(1e-3); rng = np.random.default_rng(SEED + 2)
for step in range(BUDGET_S):
    idx = rng.integers(0, len(xtr), BATCH)
    pred = forward(xtr[idx], tp["w"], tp["c"], BITS, "A2")
    d2 = ((pred[:, None, :] - code[None]) ** 2).sum(-1)
    lg = -d2; lg -= lg.max(1, keepdims=True)
    p = np.exp(lg - np.log(np.exp(lg).sum(1, keepdims=True)))
    y_soft = p @ code
    w = sp["U"] @ sp["V"].T
    _l, gw, gc = loss_grad(xtr[idx], y_soft, w, sp["c"], BITS, times, ones, "A2", compute_grad_c=True)
    gU = gw @ sp["V"]; gV = gw.T @ sp["U"]
    gn = math.sqrt(float((gU * gU).sum() + (gV * gV).sum() + (gc * gc).sum())); sc = min(1.0, 1 / max(gn, 1e-12))
    opt.step(sp, {"U": gU * sc, "V": gV * sc, "c": gc * sc})
    if (step + 1) % 1000 == 0:
        print("student", step + 1, flush=True)
w_s = sp["U"] @ sp["V"].T
np.savez_compressed(ROOT / "checkpoints" / "item06_student.npz", U=sp["U"], V=sp["V"], c=sp["c"])
sm = metrics(w_s, sp["c"])
tp_n = int(tp["w"].size + tp["c"].size); sp_n = int(sp["U"].size + sp["V"].size + sp["c"].size)
rec = {"study": "item06_distill", "rank": RANK, "teacher_steps": BUDGET_T, "student_steps": BUDGET_S,
       "teacher_params": tp_n, "student_params": sp_n, "compression": tp_n / sp_n,
       "teacher_val": tm, "student_val": sm, "teacher_acc_retention": sm["token_acc"] / max(tm["token_acc"], 1e-12),
       "limits": "Original ARC math for teacher and student per-step computation; rank-16 factorization is optimization-side compression; single seed, soft-bit MSE distillation only."}
(ROOT / "results" / "item06_distill.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: rec[k] for k in ("compression", "teacher_val", "student_val", "teacher_acc_retention")}, indent=2))
