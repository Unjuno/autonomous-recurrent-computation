"""Check trial coverage and print seed-level summaries."""
import csv
from pathlib import Path
import numpy as np


def read(name, fields):
    with Path(__file__).with_name(name+'.csv').open() as f:
        rows = list(csv.DictReader(f))
    d = {}
    for r in rows:
        key = (r['task'], int(r['seed']), *(int(r[k]) for k in fields))
        assert key not in d
        d[key] = {k:float(v) for k,v in r.items() if k not in ('units','task') and v}
        assert np.isfinite(list(d[key].values())).all()
    return d


def main():
    scores = read('scores', ['cycle','prep','updates'])
    scores.update(read('xor',['cycle','prep','updates']))
    roles = read('roles',['K','trained'])
    lesions = read('lesions',['K'])
    budget = read('budget',['K','prep'])
    assert len(budget)==180
    assert (len(scores),len(roles),len(lesions)) == (132,72,36)
    for task in ('text','grammar','xor'):
        for k in (1,6):
            print(task,k)
            def vals(d,key,*suffix):
                return np.array([d[task,i,k,*suffix][key] for i in range(6)])
            print('frozen medians', [round(np.median(vals(budget,'bits',t)),5)
                                     for t in (0,6,12,18,24)])
            if task!='text':
                for field in ('action_rms','synonym_rms'):
                    print(field,[round(np.mean(vals(budget,field,t)),5) for t in (0,6,12)])
                for t in (0,6,12):
                    np.testing.assert_allclose(vals(budget,'synonym_rms',t)/vals(budget,'action_rms',t),
                                               vals(roles,'ratio'+str(t),1),rtol=1e-5)
            plans = [(12,700)] if task=='xor' else [(0,700),(6,700),(12,700),(0,1065),(6,845)]
            for p,n in plans:
                b = vals(scores,'bits',p,n)
                print(p,n,round(np.median(b),6),round(np.median(vals(scores,'accuracy',p,n)),5),
                      'wins vs 12',sum(b<vals(scores,'bits',12,700)))
            for tr in (0,1):
                fields = ['both','null','adjacent','always']
                if task!='text':
                    fields += ['ratio0','ratio6','ratio12']
                print(tr, 'both/null/adjacent/always/ratios',
                      np.round([np.mean(vals(roles,f,tr)) for f in fields],4),
                      'both total',sum(vals(roles,'both',tr)))
            diff = np.stack([vals(lesions,'high'+t)-vals(lesions,'control'+t)
                             for t in ('0','6','12')]).mean(0)
            print('lesion excess median, positive seeds',np.median(diff),sum(diff>0))


if __name__ == '__main__':
    main()
