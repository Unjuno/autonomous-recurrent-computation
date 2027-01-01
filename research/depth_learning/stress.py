"""Retention-first comparison. No checkpoint chosen on this evaluation block."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .model import corpus
from .polish import continue_training, evaluate
from .followup import get_rows
from .collect import write, conditions

GROUPS = (('weighted',0),('protect',4),('logit',16))


def worker(config):
    args,seed = config
    train,calib,_,test = corpus(args.path,section='stress')
    w = np.load(args.src/f'387-{seed}-mix.npy')
    continue_training(train,w,seed,'logit',16)
    rows = []
    for mode,strength in GROUPS:
        params = w if mode=='logit' else np.load(args.controls/f'{mode}-{strength}-{seed}.npy')
        rows.append(evaluate(params,calib,test,seed,mode,strength,'stress'))
    return rows


def report(rows):
    idx = {(r['mode'],r['seed']):r for r in rows}
    if len(rows)!=18 or len(idx)!=18:
        raise ValueError('expected eighteen different cases')
    for m,strength in GROUPS:
        group = [idx[m,i] for i in range(1,7)]
        if any(r['split']!='stress' or r['n']!=8192 or r['strength']!=strength for r in group):
            raise ValueError('incorrect condition')
        print(m, {k:sum(conditions(r,r)[k] for r in group)
                  for k in ('accuracy_up','bits_down','probe_up','hold90','strong')})
        for stem in ('acc','bits','probe_acc','probe_r2_'):
            print(stem,np.round([np.median([r[stem+str(i)] for r in group]) for i in range(4)],5))
        for key in ('net02','retain02','repair02'):
            vals = [r[key] for r in group]
            print(key,np.round([min(vals),np.median(vals),max(vals)],5))
        print({key:int(sum(r[key] for r in group))
               for key in ('cc02','wc02','cw02','ww02','stable02','durable_fix02','retained_fix023')})
        for key in ('acc0','acc2','retain02','net02'):
            dif = [idx[m,i][key]-idx['weighted',i][key] for i in range(1,7)]
            print(key,'vs weighted', np.round(dif,5),np.median(dif))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv',type=Path)
    parser.add_argument('--path')
    parser.add_argument('--src',type=Path)
    parser.add_argument('--controls',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    if args.path:
        with ProcessPoolExecutor(args.workers) as pool:
            write(args.csv,[row for group in pool.map(worker,[(args,i) for i in range(1,7)])
                            for row in group])
    report(get_rows(args.csv))
