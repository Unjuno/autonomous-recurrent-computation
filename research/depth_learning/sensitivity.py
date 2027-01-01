"""Post-hoc probe sensitivity, without any changes to PS-ARC weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .collect import write
from .model import corpus
from .train import predict
from .metrics import probe


def job(config):
    args, seed, rule = config
    _, fit, _, test = corpus(args.path, probe_size=16384)
    w = np.load(args.src/f'387-{seed}-{rule}.npy')
    _, a = predict(w,fit,7)
    _, x = predict(w,test,7)
    rows = []
    for method in ('refit','frozen40'):
        # Same test states. Fixed decoder has the same fitting inputs at all exits.
        calib = a if method=='refit' else np.broadcast_to(a[2],a.shape)
        row = dict(seed=seed,rule=rule,decoder=method,fit_n=len(fit),test_n=len(test))
        row.update(probe(calib,fit[:,8],x,test[:,8]))
        rows.append(row)
    return rows


def report(path):
    import csv
    with path.open(newline='') as f:
        data = list(csv.DictReader(f))
    if len(data)!=36:
        raise ValueError('expected three rules, six seeds and two decoders')
    for r in ('mix','late','orbit'):
        for d in ('refit','frozen40'):
            rows = [x for x in data if x['rule']==r and x['decoder']==d]
            if sorted(int(x['seed']) for x in rows)!=list(range(1,7)):
                raise ValueError('missing seed')
            for stem in ('probe_r2_','probe_acc'):
                a = np.array([[float(x[stem+str(i)]) for i in range(4)] for x in rows])
                print(r,d,stem,np.round(np.median(a,0),5),
                      'rising through prep40',int((np.diff(a[:,:3])>0).all(1).sum()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--path')
    parser.add_argument('--src',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    if args.path:
        jobs = [(args,i,r) for i in range(1,7) for r in ('mix','late','orbit')]
        with ProcessPoolExecutor(args.workers) as pool:
            write(args.csv,[row for pair in pool.map(job,jobs) for row in pair])
    report(args.csv)
