from signal_check import *
rows=[]
for seed in range(910,930):
 xtr,xte=dx(seed,7001),dx(seed,7002)
 ytr,yte=targets(xtr),targets(xte)
 _,_,w0,_=data(seed)
 for task in (1,3):
  w=np.load(f'raw/{seed}_{task}_GN.npy')
  for label,weight in [('trained',w),('init',w0)]:
   _,a,_=core.rollout(xtr,weight,48,True)
   _,b,_=core.rollout(xte,weight,48,True)
   rng=np.random.default_rng([seed,7003])
   for t in TIMES:
    noisy=(b[t]+rng.normal(0,1e-4,b[t].shape))[:,:12]
    clean,noisy=probe(a[t][:,:12],b[t][:,:12],ytr,yte,noisy)
    row=dict(seed=seed,task=task,model=label,t=t)
    row.update({f'{mode}_{name}':v for mode,vals in [('clean',clean),('noise',noisy)] for name,v in zip(['u','v','z','u2','v2'],vals)})
    rows.append(row)
save_csv('signal_noport.csv',rows)
