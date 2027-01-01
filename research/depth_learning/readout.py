"""Post-hoc external readout comparison. No changes to the autonomous path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .collect import write, conditions
from .followup import get_rows
from .metrics import transitions, probe
from .model import corpus
from .train import predict

RULES = ('short','mix','late','orbit','protect')


def prefix_mean(z):
    return np.cumsum(z, axis=0, dtype=np.float64)/np.arange(1,len(z)+1)[:,None,None]


def job(config):
    args,seed,rule = config
    _,calib,_,test = corpus(args.path,section='readout')
    src = (args.controls/f'protect-4-{seed}.npy' if rule=='protect'
           else args.src/f'387-{seed}-{rule}.npy')
    w = np.load(src)
    z,s = predict(w,test,7)
    _,a = predict(w,calib,7)
    hidden = probe(a,calib[:,8],s,test[:,8])
    rows = []
    for agg,out in [('raw',z),('mean',prefix_mean(z))]:
        if agg=='mean' and rule=='short':
            continue
        row = dict(mode=rule+'_'+agg,seed=seed,split='readout')
        row.update(transitions(test[:,8],out))
        row.update(hidden)
        rows.append(row)
    return rows


def report(rows):
    idx = {(r['mode'],r['seed']):r for r in rows}
    if len(rows)!=54 or len(idx)!=54:
        raise ValueError('expected 54 cases')
    for rule in RULES:
        for agg in (['raw'] if rule=='short' else ['raw','mean']):
            group = [idx[rule+'_'+agg,i] for i in range(1,7)]
            if any(r['split']!='readout' or r['n']!=8192 for r in group):
                raise ValueError('incorrect condition')
            checks = [conditions(r,idx['short_raw',r['seed']]) for r in group]
            print(rule,agg,{k:sum(c[k] for c in checks) for k in checks[0]})
            for stem in ('acc','bits'):
                print(stem,np.round([np.median([r[stem+str(i)] for r in group]) for i in range(4)],5))
            print('median retention, repair, net',
                  np.round([np.median([r[k] for r in group]) for k in ('retain02','repair02','net02')],5))
            print('total WC CW CC stable',
                  [int(sum(r[k] for r in group)) for k in ('wc02','cw02','cc02','stable02')])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--path')
    p.add_argument('--src',type=Path)
    p.add_argument('--controls',type=Path)
    p.add_argument('--workers',type=int,default=7)
    args = p.parse_args()
    if args.path:
        jobs = [(args,i,r) for i in range(1,7) for r in RULES]
        with ProcessPoolExecutor(args.workers) as pool:
            write(args.csv,[row for pair in pool.map(job,jobs) for row in pair])
    report(get_rows(args.csv))
