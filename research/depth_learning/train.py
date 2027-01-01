"""Run from repository root with python -m research.depth_learning.train."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from arc.core import activation
from .model import corpus, init, forward, backward, step
from .metrics import transitions, probe


def probability(z):
    p = np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)


def direction(z, y, rule):
    """Gradients on logits. Earlier decisions are detached references."""
    p = probability(z)
    n = len(y)
    rows = np.arange(n)
    dz = p.copy()
    dz[:,rows,y] -= 1
    if rule in ('short','long','sample'):
        dz[:-1] = 0
        return dz/n
    if rule in ('guard','joint','ramp'):
        # Protect correct forecasts with distillation. On errors, ask the
        # next exit to improve the true-vs-best-rival margin by 0.25.
        rivals = z.copy()
        rivals[:,rows,y] = -np.inf
        other = rivals.argmax(-1)
        margin = z[:,rows,y] - rivals.max(-1)
        for j in (1,2):
            ok = z[j-1].argmax(1) == y
            dz[j,ok] += .75*(p[j,ok]-p[j-1,ok])
            goal = np.where(ok, np.minimum(margin[j-1], .5), margin[j-1]+.25)
            force = .5*np.clip(goal-margin[j],0,1)
            dz[j,rows,y] -= force
            dz[j,rows,other[j]] += force
        if rule == 'ramp':
            # A softer margin term and modest late emphasis. CE everywhere.
            dz = .5*dz + .5*direction(z,y,'mix')*(3*n)
            dz *= np.array([.8,1,1.2],dtype=z.dtype)[:,None,None]
    elif rule == 'late':
        dz *= np.array([.5,1,1.5],dtype=z.dtype)[:,None,None]
    elif rule == 'settle':
        dz[1:] += 2*(p[1:]-p[:-1])
    elif rule not in ('mix','orbit','joint'):
        raise ValueError(rule)
    return dz/(3*n)


def predict(w, data, beta):
    logits, states = [], []
    for start in range(0,len(data),128):
        z,_,s = forward(w,data[start:start+128,:8],4,beta)
        logits.append(z)
        states.append(s)
    return np.concatenate(logits,axis=1),np.concatenate(states,axis=1)


def fit(job):
    args, rule, seed = job
    train, calib, val, test = corpus(args.path)
    width = args.width
    w = init(width,seed)
    rng = np.random.default_rng(seed+100)
    m,v = np.zeros_like(w),np.zeros_like(w)
    total = round(args.steps*63 / {'short':27,'sample':45}.get(rule,63))
    elapsed = time.monotonic()
    budget = 0
    for t in range(1,total+1):
        batch = train[rng.integers(len(train),size=args.batch)]
        count = {'short':1,'sample':1+(t-1)%3}.get(rule,3)
        z,h,_ = forward(w,batch[:,:8],count,args.beta)
        dz = direction(z,batch[:,8],rule)
        terminal = None
        force = {'orbit':.5,'joint':.5,'ramp':.3*max(0.,2*t/total-1)}.get(rule,0.)
        if force:
            # End of exit 2 should re-enter the orbit of the end of exit 1.
            # Only the endpoint receives this direct derivative.
            prev = h[-18][0]
            last = activation(h[-1][0] @ w[h[-1][2]].T)[0]
            terminal = force*(last-prev)/(prev.size*(np.mean(prev**2)+1e-4))
        grad = backward(w,h,dz,terminal)
        step(w,m,v,grad,t,total,args.scale)
        budget += len(h)
    name = f'{width}-{seed}-{rule}'
    if args.save:
        np.save(args.folder/(name+'.npy'),w)
    print(name, 'trained', round(time.monotonic()-elapsed,1), flush=True)
    held = test if args.test else val
    z,s = predict(w,held,args.beta)
    _,h = predict(w,calib,args.beta)
    out = dict(width=width,seed=seed,rule=rule,updates=total,batch=args.batch,beta=args.beta,
               steps=budget,scale=args.scale,split='test' if args.test else 'validation')
    out.update(transitions(held[:,8],z))
    out.update(probe(h,calib[:,8],s,held[:,8]))
    (args.folder/(name+'.json')).write_text(json.dumps(out, allow_nan=False))
    print(name, [round(out[f'acc{i}'],4) for i in range(4)],flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('path')
    ap.add_argument('folder',type=Path)
    ap.add_argument('--rules',nargs='+',default=['short','long','sample','mix','late','guard','settle'])
    ap.add_argument('--seeds',nargs='+',type=int,default=[0])
    ap.add_argument('--steps',type=int,default=384)
    ap.add_argument('--width',type=int,default=387)
    ap.add_argument('--batch',type=int,default=32)
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument("--scale",type=float,default=1.)
    ap.add_argument('--beta',type=float,default=7.)
    ap.add_argument('--test',action='store_true')
    ap.add_argument('--save',action='store_true')
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    jobs = [(args,rule,seed) for seed in args.seeds for rule in args.rules]
    with ProcessPoolExecutor(args.workers) as p:
        list(p.map(fit,jobs))


if __name__ == '__main__':
    main()
