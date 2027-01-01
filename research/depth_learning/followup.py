"""Apply validation-only selection and check the extra-training experiment."""
import argparse
from pathlib import Path
import numpy as np
from .collect import write, load_json, conditions


def select(pilot):
    pool = [r for r in pilot if r['mode']!='plain']
    if len(pool)!=6 or any(r['seed']!=0 or r['split']!='validation' for r in pilot):
        raise ValueError("need six pilot candidates")
    valid = [r for r in pool if r['retain02']>=.9 and r['net02']>0 and r['acc2']>=.3989]
    if valid:
        return min(valid,key=lambda r:r['bits2'])
    positive = [r for r in pool if r['net02']>0]
    return max(positive or pool,key=lambda r:(r['retain02'],-r['bits2']))


def get_rows(path):
    import csv
    with path.open(newline='') as f:
        return [{k:v if k in ('mode','split') else float(v) if v else None
                 for k,v in row.items()} for row in csv.DictReader(f)]


def report(pilot, fresh):
    winner = select(pilot)
    selected = winner['mode']
    names = ('start','plain','weighted',selected)
    index = {(r['mode'],r['seed']):r for r in fresh}
    if len(fresh)!=24 or set(index)!={(m,s) for m in names for s in range(1,7)}:
        raise ValueError("missing or duplicate cases")
    for r in fresh:
        if r['split']!='fresh' or r['n']!=8192 or r['strength']!=(winner['strength'] if r['mode']==selected else 0):
            raise ValueError("unexpected condition")
        for t in ('01','12','02','23'):
            if sum(r[k+t] for k in ('cc','wc','cw','ww'))!=8192:
                raise ValueError("incorrect counts")
    print('selection',selected,winner['strength'])
    for m in names:
        rows = [index[m,i] for i in range(1,7)]
        print(m,'strong',sum(conditions(r,r)['strong'] for r in rows))
        fields = ['acc','bits','probe_acc','probe_r2_']
        for stem in fields:
            print(stem,np.round([np.median([r[stem+str(j)] for r in rows]) for j in range(4)],5))
        for k in ('net02','repair02','retain02','stable02','durable_fix02','retained_fix023'):
            vals = np.array([r[k] for r in rows])
            print(k,np.round([vals.min(),np.median(vals),vals.max()],5))
        for k in ('cc02','wc02','cw02','ww02','stable02','durable_fix02','retained_fix023'):
            print(k,int(sum(r[k] for r in rows)),end=' ')
        print()
    for control in ('plain','weighted'):
        for key in ('acc0','acc2','bits2','retain02','net02','probe_r2_2'):
            d = np.array([index[selected,i][key]-index[control,i][key] for i in range(1,7)])
            print('vs',control,key,np.round(d,5),np.median(d))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--join',type=Path,nargs=2)
    args = parser.parse_args()
    a,b = args.folder/'continuation_val.csv',args.folder/'continuation_test.csv'
    if args.join:
        args.folder.mkdir(exist_ok=True,parents=True)
        write(a,load_json(args.join[0]))
        write(b,load_json(args.join[1]))
    report(get_rows(a),get_rows(b))
