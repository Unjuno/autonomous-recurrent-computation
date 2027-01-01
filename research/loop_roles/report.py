"""Aggregate local sensitivities, finite interventions, and a unit-identity null."""
import csv
import sys
from pathlib import Path
import numpy as np
from .probe import measure, TIMES, UNITS
from .study import grammar, data, forward


def switching(r):
    return (r.max(0) == 1) & (r.min(0) == -1)


def aggregate(w, test, task):
    a,b,r,s,f = measure(w, test, task)
    labels = r[list(TIMES)]
    confirmed = labels * (labels == f)
    rng = np.random.default_rng(913)
    null = np.stack([rng.permuted(np.tile(row,(1000,1)),axis=1)
                     for row in confirmed])
    flips = switching(confirmed)
    result = dict(grad=int(switching(labels).sum()), swap=int(switching(f).sum()),
                  both=int(flips.sum()), null=float(switching(null).sum(1).mean()),
                  adjacent=int(np.sum(r[1:]*r[:-1] == -1)),
                  always=int(np.sum(np.all(r[1:]*r[:-1] == -1,axis=0))),
                  units=' '.join(map(str, UNITS[flips])))
    if task != 'text':
        x = test[:, :8]
        hs = forward(w,x,12,keep=True)[1]
        dist = []
        for change in (1, 3 if task=='xor' else 2):
            alt = x.copy()
            alt[:,6] ^= change
            other = forward(w,alt,12,keep=True)[1]
            dist.append([np.mean((hs[7+t][1]-other[7+t][1])**2) for t in TIMES])
        for i,t in enumerate(TIMES):
            result[f'ratio{t}'] = float(np.sqrt(dist[1][i]/dist[0][i]))
    else:
        result.update(ratio0='',ratio6='',ratio12='')
    return result


def main():
    for seed in range(6):
        for task in ('grammar','xor','text'):
            test = data(sys.argv[1])[1] if task=='text' else grammar(task=='xor')[1]
            for k in (1,6):
                learned = np.load(Path(sys.argv[2])/f'{task}-{seed}-{k}.npy')
                raw = np.linalg.qr(np.random.default_rng(seed).normal(size=learned.shape))[0].astype('f')
                for trained, w in enumerate((raw, learned)):
                    row = dict(task=task, seed=seed, K=k, trained=trained, **aggregate(w,test,task))
                    if seed==0 and task=='grammar' and k==1 and not trained:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(row),lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()


if __name__ == '__main__':
    main()
