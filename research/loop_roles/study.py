"""CPU PS-ARC language and controlled agreement experiments."""
import csv
import hashlib
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from arc.core import activation

N = 32
BITS = (2*((np.arange(16)[:, None] >> np.arange(4)) & 1)-1).astype('f')
CODE = (2*((((BITS+1)/2) @ ((BITS[1:]+1)/2).T) % 2)-1)/0.9375
READ = np.zeros(N, 'f')
READ[12:14] = [2**-0.5, -2**-0.5]
HASH = '5b845410a64ff5534eb68d2ac115fc969a757613687a9f366fce61d77bd28ae4'


def data(path):
    raw = Path(path).read_bytes()[:240000]
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError("unexpected corpus")
    b = np.frombuffer(raw, 'u1')
    top = np.argsort(-np.bincount(b[:200000], minlength=256), kind='stable')[:15]
    ids = np.full(256, 15)
    ids[top] = np.arange(15)
    return [np.lib.stride_tricks.sliding_window_view(ids[z], 9)
            for z in (b[:200000], b[200000:])]


def grammar(hard=False):
    # Eight subjects (number = parity), four cues (action = parity).
    # Hold out one distractor per subject. Labels encode number and action.
    i, j, d, p, q = np.indices((8, 4, 8, 4, 4)).reshape(5, -1)
    rows = np.stack([12+p, 12+q, i, 12+p, d, 12+q, 8+j, np.full_like(i, 15),
                     2*(i%2)+j%2], axis=1)
    if hard:
        rows[:,8] = 2*((i ^ (i>>1))%2) + ((j ^ (j>>1))%2)
    held = d//2 == i//2
    return rows[~held], rows[held]


def forward(w, x, prep, start=0, state=None, keep=False):
    h = np.zeros((len(x), N), 'f') if state is None else state
    history, out = [], []
    for t in range(start, 23+prep):
        k = 0 if t < 8 else 1+(t-8)%(len(w)-1)
        if t < 8:
            h = h.copy()
            h[:, :4] += BITS[x[:, t]]
        old = h
        h, d = activation(h @ w[k].T)
        if keep:
            history.append((old, h, d, k))
        if t >= 8+prep:
            out.append(h @ READ)
    return np.stack(out, axis=1) @ CODE.T, history


def gradient(w, batch, prep):
    logits, history = forward(w, batch[:, :8], prep, keep=True)
    prob = np.exp(logits-logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    prob[np.arange(len(batch)), batch[:, 8]] -= 1
    direct = prob @ CODE / len(batch)
    g = np.zeros_like(w)
    adj = np.zeros_like(history[0][0])
    for t in reversed(range(len(history))):
        old, _, d, k = history[t]
        if t >= 8+prep:
            adj += direct[:, t-8-prep, None]*READ
        dz = adj*d
        g[k] += dz.T @ old
        adj = dz @ w[k]
    return g


def fit(train, seed, k, prep, updates):
    rng = np.random.default_rng(seed)
    w = np.linalg.qr(rng.normal(size=(k+1, N, N)))[0].astype('f')
    rng = np.random.default_rng(100+seed)
    m, v = np.zeros_like(w), np.zeros_like(w)
    for t in range(1, updates+1):
        g = gradient(w, train[rng.integers(len(train), size=64)], prep)
        g *= min(1., 1./max(float(np.linalg.norm(g)), 1e-10))
        m = .9*m + .1*g
        v = .999*v + .001*g*g
        w -= .003 * (m/(1-.9**t)) / (np.sqrt(v/(1-.999**t))+1e-8)
    return w


def evaluate(w, test, prep):
    logits = np.vstack([forward(w, batch, prep)[0] for batch in np.array_split(test, 40)])
    y = test[:, 8]
    loss = np.logaddexp.reduce(logits, axis=1)-logits[np.arange(len(y)), y]
    return float(loss.mean()/np.log(2)), float((logits.argmax(1)==y).mean())


def run(job):
    path, kind, seed, k, prep, steps = job
    train, test = data(path) if kind=='text' else grammar(kind == 'xor')
    w = fit(train, seed, k, prep, steps)
    bits, acc = evaluate(w, test, prep)
    if prep == 12:
        np.save(Path(sys.argv[2])/f'{kind}-{seed}-{k}.npy', w)
    return [kind, seed, k, prep, steps, bits, acc]


if __name__ == '__main__':
    Path(sys.argv[2]).mkdir(exist_ok=True, parents=True)
    jobs = [(sys.argv[1], kind, seed, k, prep, steps)
            for seed in range(6) for kind in ('text', 'grammar') for k in (1, 6)
            for prep, steps in ((12, 700), (0, 700), (6, 700), (0, 1065), (6, 845))]
    if '--xor' in sys.argv:
        jobs = [(sys.argv[1], 'xor', seed, k, 12, 700)
                for seed in range(6) for k in (1,6)]
    with ProcessPoolExecutor(5) as pool:
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['task','seed','cycle','prep','updates','bits','accuracy'])
        for row in pool.map(run, jobs):
            writer.writerow(row)
            sys.stdout.flush()
