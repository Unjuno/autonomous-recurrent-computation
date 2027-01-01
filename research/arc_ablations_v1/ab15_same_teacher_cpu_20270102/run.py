import json, math, platform, statistics as st
import numpy as np
import torch

torch.set_num_threads(1)
N,H,B,UPDATES=32,12,64,300
SEEDS=range(202701020,202701025)
TIMES=(3,7,11) # zero-based; physical updates 4,8,12
ARMS={'terminal':(0.,0.,1.),'repeated':(1/3,1/3,1/3)}

def phi(z):
    return torch.where(z<-.5,-1+.625/(1+.8*(-.5-z)).clamp_min(1e-12),torch.where(z>.5,1-.375/(1+4*(z-.5)).clamp_min(1e-12),z+.5*z*z))

def forward(x,w):
    out=[]
    for t in range(H):
        x=phi(x@w.T)
        if t in TIMES: out.append((x[:,12]-x[:,13])/math.sqrt(2))
    return torch.stack(out,1)

def audit(x,w,y,var):
    # Independent NumPy FP64 recurrence; mask branches, no Torch forward.
    h=x.astype('float64'); w=w.astype('float64'); outputs=[]
    for t in range(H):
        z=h@w.T; h=z+z*z/2
        lo=z<-.5; hi=z>.5
        h[lo]=-1+.625/(1+.8*(-.5-z[lo]))
        h[hi]=1-.375/(1+4*(z[hi]-.5))
        if t in TIMES: outputs.append((h[:,12]-h[:,13])/np.sqrt(2))
    pred=np.stack(outputs,1)
    return np.mean((pred-y[:,None])**2,axis=0)/var

def main():
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        x=np.zeros((2048,N),np.float32); x[:,:2]=rng.uniform(-.4,.4,(len(x),2))
        y=np.sum(x[:,:2]**2,axis=1); var=float(np.var(y[:1024],dtype=np.float64))
        idx=rng.integers(0,1024,(UPDATES,B)); initial=rng.normal(0,N**-.5,(N,N)).astype(np.float32)
        xt,yt=torch.from_numpy(x),torch.from_numpy(y)
        for name,weights in ARMS.items():
            w=torch.nn.Parameter(torch.from_numpy(initial.copy())); opt=torch.optim.AdamW([w],lr=.003,weight_decay=.01)
            alpha=torch.tensor(weights)
            for step,i in enumerate(idx):
                opt.param_groups[0]['lr']=.0003+.0027*(1+math.cos(math.pi*step/(UPDATES-1)))/2
                loss=((((forward(xt[i],w)-yt[i,None])**2).mean(0)/var)*alpha).sum()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([w],1.); opt.step()
            row={'seed':seed,'arm':name}
            for split,s in [('val',slice(1024,1536)),('test',slice(1536,2048))]:
                with torch.no_grad(): p=forward(xt[s],w); m=((p-yt[s,None])**2).mean(0)/var
                m=m.numpy(); a=audit(x[s],w.detach().numpy(),y[s],var)
                row[split]=m.tolist(); row[split+'_audit_max_abs']=float(np.max(np.abs(a-m)))
            rows.append(row)
    print(json.dumps({'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'cpu':'Intel Xeon Platinum 8573C','threads':torch.get_num_threads(),'clock':'unmeasured','dtype':'FP32 train/eval, FP64 audit'},'rows':rows},indent=2,allow_nan=False))

if __name__=='__main__': main()
