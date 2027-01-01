"""Join original per-run JSON records. No selection by test performance."""
import argparse
import csv
import json
import itertools
from pathlib import Path
import numpy as np

RULES = ('short','sample','mix','late','orbit','ramp')
PILOT = ('short','long','sample','mix','late','guard','settle')
REFINE = ('short','long','sample','guard','settle','orbit','joint','late')


def load_json(directory):
    return [json.loads(f.read_text()) for f in sorted(directory.rglob('*.json'))]


def write(file, rows):
    with file.open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def validate(rows):
    index = {(r['seed'],r['rule']) for r in rows}
    if len(rows)!=36 or index != set(itertools.product(range(1,7),RULES)):
        raise ValueError("missing, unexpected or duplicate confirmation trials")
    for r in rows:
        if (r['width'],r['batch'],r['beta'],r['scale'],r['steps'],r['split'],r['n']) != (
                387,32,7.,.1,24192,'test',8192):
            raise ValueError("incorrect conditions")
        for i,j in ((0,1),(1,2),(2,3),(0,2)):
            a,b,c,d = (r[f'{tag}{i}{j}'] for tag in ('cc','cw','wc','ww'))
            if (a+b+c+d!=r['n'] or a+b!=r[f'acc{i}']*r['n'] or a+c!=r[f'acc{j}']*r['n']):
                raise ValueError("transition counts disagree")
        if not all(np.isfinite(v) for v in r.values() if isinstance(v,float)):
            raise ValueError("nonfinite measurement")


def conditions(r, short):
    def rise(key,sign=1):
        a,b,c = [sign*r[key+str(j)] for j in range(3)]
        return a<b<c
    acc, bits, probe = rise('acc'), rise('bits',-1), rise('probe_r2_')
    hold = r['retain02'] is not None and r['retain02']>=.9
    return dict(accuracy_up=acc, bits_down=bits, probe_up=probe, hold90=hold,
                strong=acc and bits and probe and hold and r['wc02']>r['cw02'],
                cost_win=r['acc2']>short['acc0'] and r['bits2']<short['bits0'])


def report(rows):
    validate(rows)
    baseline = {r['seed']:r for r in rows if r['rule']=='short'}
    fields = ('acc0','acc1','acc2','acc3','bits0','bits1','bits2','bits3',
              'probe_acc0','probe_acc1','probe_acc2','probe_acc3',
              'probe_r2_0','probe_r2_1','probe_r2_2','probe_r2_3',
              'wc02','cw02','net02','repair02','retain02','wc12','cw12',
              'stable02','stable03','durable_fix02','durable_fix03','retained_fix023')
    for rule in RULES:
        group = [r for r in rows if r['rule']==rule]
        checks = [conditions(r,baseline[r['seed']]) for r in group]
        summary = {key:sum(c[key] for c in checks) for key in checks[0]}
        for key in fields:
            summary[key] = np.median([r[key] for r in group])
        for key in ('wc02','cw02','cc02','ww02','stable02','stable03','durable_fix02',
                    'durable_fix03','retained_fix023','wc01','cw01','wc12','cw12'):
            summary['total_'+key] = sum(r[key] for r in group)
        yield dict(rule=rule,**summary)


def read(path):
    with path.open(newline='') as src:
        rows = list(csv.DictReader(src))
    return [{k:v if k in ('rule','split') else float(v) if v else None
             for k,v in r.items()} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--join',nargs=4,type=Path,metavar=('PILOT','SCALE','REFINE','TEST'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.join:
        a,b,c,d = map(load_json,args.join)
        if (len(a),len(b),len(c))!=(7,7,8) or any(r['split']!='validation' for r in a+b+c):
            raise ValueError("incomplete validation set")
        for row in a:
            row.setdefault('scale',1.)
        validate(d)
        write(args.out/'validation.csv',a+b+c)
        write(args.out/'test.csv',d)
    write(args.out/'summary.csv',list(report(read(args.out/'test.csv'))))


if __name__ == '__main__':
    main()
