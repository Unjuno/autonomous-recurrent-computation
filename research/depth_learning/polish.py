"""Post-screen experiment: short continuation from the common mix checkpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from .model import corpus, forward, backward, step
from .train import probability, predict, direction
from .metrics import probe, transitions


def refine(z,y,strength,mode):
    if mode=='plain':
        return direction(z,y,'mix')
    p = probability(z)
    teacher = p.mean(0,keepdims=True)
    base = direction(z,y,'mix') * np.array([.75,1.,1.25],z.dtype)[:,None,None]
    if mode=='weighted':
        return base
    # Pool the forecasts for training only. Teacher has no derivative.
    if mode=='prefix':
        # Training only. Each teacher averages logits up to its own exit.
        targets = z.cumsum(0)/np.arange(1,4,dtype=z.dtype)[:,None,None]
        correction = p-probability(targets)
    elif mode=='pool':
        correction = p-teacher
    elif mode=='protect':
        # If the first exit is right, use it as a fixed target for later
        # exits. Otherwise, allow larger steps away from the pooled target.
        ok = (z[0].argmax(1)==y)[None,:,None]
        correction = np.where(ok,p-p[:1],.2*(p-teacher))
    elif mode=='logit':
        # Remove per-example scalar offset before aligning the 3 forecasts.
        centered = z-z.mean(2,keepdims=True)
        correction = (centered-centered.mean(0,keepdims=True))/16
    else:
        raise ValueError(mode)
    return base+strength*correction/(3*len(y))


def continue_training(train,w,seed,mode,strength):
    m,v = np.zeros_like(w),np.zeros_like(w)
    rng = np.random.default_rng(4500+seed)
    if mode!='start':
        for t in range(1,97):
            batch = train[rng.integers(len(train),size=32)]
            z,h,_ = forward(w,batch[:,:8],3)
            dz = refine(z,batch[:,8],strength,mode)
            g = backward(w,h,dz)
            step(w,m,v,g,t,96,.03)
    return w


def evaluate(w,calib,val,seed,mode,strength,split):
    z,s = predict(w,val,7)
    _,a = predict(w,calib,7)
    result = dict(seed=seed,mode=mode,strength=strength,split=split)
    result.update(transitions(val[:,8],z))
    result.update(probe(a,calib[:,8],s,val[:,8]))
    return result


def job(config):
    args, seed, mode, strength = config
    train,calib,val,fresh = corpus(args.path,section='fresh' if args.test else 'test')
    w = np.load(args.src/f'387-{seed}-mix.npy')
    continue_training(train,w,seed,mode,strength)
    result = evaluate(w,calib,fresh if args.test else val,seed,mode,strength,
                      'fresh' if args.test else 'validation')
    name = f'{mode}-{strength}-{seed}'
    (args.out/(name+'.json')).write_text(json.dumps(result,allow_nan=False))
    np.save(args.out/(name+'.npy'), w)
    print(name,result['retain02'],result['net02'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--test',action='store_true')
    p.add_argument('--select',nargs=2)
    p.add_argument('--workers',type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.test:
        if not args.select or args.select[0] not in ('protect','pool','logit') or args.select[1] not in ('4','16'):
            p.error('pass --select MODE STRENGTH from validation')
        modes = [('start',0),('plain',0),('weighted',0),(args.select[0],int(args.select[1]))]
        seeds = range(1,7)
    else:
        modes = [('plain',0)]+[(mode,s) for mode in ('pool','logit','protect') for s in (4,16)]
        seeds = [0]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(job,[(args,i,m,s) for i in seeds for m,s in modes]))
