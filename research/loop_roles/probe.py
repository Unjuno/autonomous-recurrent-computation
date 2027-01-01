"""Same-coordinate contrasts at matched phases, with finite swap checks."""
import csv
import sys
from pathlib import Path
import numpy as np
from .study import forward, grammar, data, READ, CODE, N

TIMES = (0, 6, 12)
UNITS = np.delete(np.arange(N), [12, 13])


def contrasts(task):
    c = np.zeros((2, 16))
    c[:, :4] = ([[1, 1, -1, -1], [1, -1, 1, -1]] if task != "text"
                else [[1, -1, 0, 0], [0, 0, 1, -1]])
    return c.astype('f')


def derivatives(w, history, c):
    direct = c @ CODE
    adj = np.zeros((2, len(history[0][0]), N), 'f')
    result = []
    for t in range(34, 7, -1):
        _, _, d, k = history[t]
        if t >= 20:
            adj += direct[:, t-20, None, None] * READ
        adj = (adj*d) @ w[k]
        if t <= 20:
            result.append(adj.copy())
    return result[::-1]


def roles(effects):
    # [time, contrast, unit]. Zero means weak or not selective.
    a, b = effects.transpose(1, 0, 2)
    strong = np.maximum(a,b) >= np.maximum(a,b).mean(-1, keepdims=True)/2
    return strong * ((a > 1.5*b).astype(int) - (b > 1.5*a).astype(int))


def swaps(w, x, history, c, task):
    # Donors differ in one token in grammar. Text donors are unrelated contexts.
    donors = []
    if task != 'text':
        for j, change in ((2,1), (6,1), (6,3 if task == 'xor' else 2)):
            alt = x.copy()
            alt[:, j] ^= change
            donors.append(forward(w, alt, 12, keep=True)[1])
    out = []
    for t in TIMES:
        h = history[t+7][1]
        base = forward(w, x, 12, t+8, h)[0]
        changes = []
        for donor in donors or [None]:
            other = donor[t+7][1] if donor is not None else np.roll(h, 1, axis=0)
            batch = np.repeat(h[None], N, axis=0)
            i = np.arange(N)
            batch[i, :, i] = other.T
            pred = forward(w, x, 12, t+8, batch.reshape(-1,N))[0].reshape(N,len(h),16)
            changes.append(np.abs((pred-base) @ c.T).mean(1).T)
        if task != 'text':
            out.append(np.stack([changes[0][0], changes[1][1], changes[2][1]]))
        else:
            out.append(np.vstack([changes[0], np.zeros(N)]))
    return np.array(out)


def measure(w, test, task):
    x = test[np.random.default_rng(91).permutation(len(test))[:512], :8]
    _, hist = forward(w, x, 12, keep=True)
    c = contrasts(task)
    grad = np.abs(np.asarray(derivatives(w,hist,c)))[:, :, :, UNITS]
    first = grad[:, :, :256].mean(2)
    second = grad[:, :, 256:].mean(2)
    ra, rb = roles(first), roles(second)
    stable = ra * (ra == rb)
    _, small = forward(w, x[256:320], 12, keep=True)
    effect = swaps(w, x[256:320], small, c, task)[:, :, UNITS]
    finite = roles(effect[:, :2])
    return first, second, stable, effect, finite


def main():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed K trained t unit a1 b1 a2 b2 role adjacent_flips swap_a swap_b synonym_b swap_role'.split())
    for task, test in [('grammar', grammar()[1]), ('xor', grammar(True)[1]), ('text', data(sys.argv[1])[1])]:
        for seed in range(6):
            for k in (1,6):
                learned = np.load(Path(sys.argv[2])/f'{task}-{seed}-{k}.npy')
                raw = np.linalg.qr(np.random.default_rng(seed).normal(size=learned.shape))[0].astype('f')
                for trained, w in enumerate((raw, learned)):
                    a, b, roles_g, swaps_g, labels = measure(w, test, task)
                    for j,t in enumerate(TIMES):
                        for i,u in enumerate(UNITS):
                            writer.writerow([task, seed, k, trained, t, u, *a[t,:,i], *b[t,:,i],
                                             roles_g[t,i], int(sum(roles_g[1:,i]*roles_g[:-1,i] == -1)), *swaps_g[j,:,i], labels[j,i]])
                    sys.stdout.flush()


if __name__ == '__main__':
    main()
