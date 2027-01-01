"""Exploratory selection on 512 examples, single-site lesions on disjoint 512."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .study import grammar, data, forward
from .probe import contrasts, derivatives, UNITS


def loss(z, y):
    return np.mean(np.logaddexp.reduce(z.astype(float), axis=1)-z[np.arange(len(z)),y])/np.log(2)


def lesion(w, test, task):
    shuffled = test[np.random.default_rng(91).permutation(len(test))[:1024]]
    select, held = np.split(shuffled, 2)
    _, history = forward(w, select, 12, keep=True)
    g = np.abs(np.array(derivatives(w,history,contrasts(task)))).mean(2)[:,: ,UNITS]
    a,b = g[::6].transpose(1,0,2)
    change = np.ptp((a-b)/(a+b+1e-12), axis=0)
    rms = np.stack([np.mean(history[t+7][1][:,UNITS]**2,0)**.5 for t in (0,6,12)])
    features = np.log(np.vstack([a+b, rms])+1e-10).T
    features /= np.maximum(features.std(0),1e-6)
    rank = change.argsort()
    chosen, controls = rank[-4:], rank[:15]
    cost = ((features[chosen,None]-features[controls])**2).mean(2)
    i,j = linear_sum_assignment(cost)
    alt = controls[j]
    x, y = held[:,:8], held[:,8]
    pred, hist = forward(w,x,12,keep=True)
    base = loss(pred,y)
    result = [change[chosen].mean(), change[alt].mean(), np.sqrt(cost[i,j].mean()), base]
    for t in (0,6,12):
        for group in (chosen, alt):
            h = hist[t+7][1].copy()
            h[:,UNITS[group]] = history[t+7][1][:,UNITS[group]].mean(0)
            logits = forward(w,x,12,t+8,h)[0]
            result.append(loss(logits,y)-base)
    return result


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('task seed K change control_change match_rms base high0 control0 high6 control6 high12 control12'.split())
    for seed in range(6):
        for task in ('grammar','xor','text'):
            test = data(sys.argv[1])[1] if task=='text' else grammar(task=='xor')[1]
            for k in (1,6):
                w = np.load(Path(sys.argv[2])/f'{task}-{seed}-{k}.npy')
                writer.writerow([task,seed,k,*lesion(w,test,task)])
