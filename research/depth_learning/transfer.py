"""Final follow-up. Train with prefix distillation, discard the teacher at test."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .model import corpus
from .polish import continue_training, evaluate
from .followup import get_rows
from .collect import write, conditions
from .readout import prefix_mean
from .train import predict
from .metrics import transitions, probe


def job(config):
    args,seed = config
    train,calib,_,test = corpus(args.path,section='transfer')
    w = np.load(args.src/f'387-{seed}-mix.npy')
    z,s = predict(w,test,7)
    _,a = predict(w,calib,7)
    hidden = probe(a,calib[:,8],s,test[:,8])
    rows = []
    for mode,out in [('mix',z),('mean',prefix_mean(z))]:
        row = dict(seed=seed,mode=mode,strength=0,split='transfer')
        row.update(transitions(test[:,8],out))
        row.update(hidden)
        rows.append(row)
    control = np.load(args.controls/f'weighted-0-{seed}.npy')
    rows.append(evaluate(control,calib,test,seed,'weighted',0,'transfer'))
    continue_training(train,w,seed,'prefix',8)
    rows.append(evaluate(w,calib,test,seed,'prefix',8,'transfer'))
    return rows


def report(rows):
    idx = {(r['mode'],r['seed']):r for r in rows}
    if len(rows)!=24 or len(idx)!=24:
        raise ValueError('expected 24 rows')
    for m in ('mix','mean','weighted','prefix'):
        group = [idx[m,i] for i in range(1,7)]
        if any(r['n']!=8192 or r['split']!='transfer' for r in group):
            raise ValueError('wrong evaluation section')
        print(m,{k:sum(conditions(r,r)[k] for r in group)
                 for k in ('accuracy_up','bits_down','probe_up','hold90','strong')})
        for stem in ('acc','bits','probe_r2_'):
            print(stem,np.round([np.median([r[stem+str(i)] for r in group]) for i in range(4)],5))
        for key in ('net02','retain02','repair02'):
            vals = [r[key] for r in group]
            print(key,np.round([min(vals),np.median(vals),max(vals)],5))
        print('WC CW CC stable',
              [int(sum(r[k] for r in group)) for k in ('wc02','cw02','cc02','stable02')])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('csv',type=Path)
    p.add_argument('--path')
    p.add_argument('--src',type=Path)
    p.add_argument('--controls',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args = p.parse_args()
    if args.path:
        with ProcessPoolExecutor(args.workers) as pool:
            write(args.csv,[row for group in pool.map(job,[(args,i) for i in range(1,7)])
                            for row in group])
    report(get_rows(args.csv))
