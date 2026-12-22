from runner import data, core, np, csv
from itertools import permutations
with open('io.csv','w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow('seed condition undo i j start nmse2 nmse3'.split())
    for seed in range(910,930):
        x,y,*_=data(seed)
        y=y[:,:2]
        w=np.load(f'raw/{seed}_1_GN.npy')
        sd=y[:2048].std(0)
        cache={}
        for undo in (0,1):
            a=x.copy()
            if not undo:
                a[:,[0,1]]=a[:,[1,0]]
            cache[undo]=np.stack(core.rollout(a[2048:],w,4,True)[1],1)
        for name in ['fixed','input','output','both','delay','shift']:
            best=np.inf
            for u in ([0,1] if name in ('input','both') else [int(name in ('delay','shift'))]):
                search=name in ('output','both')
                for i,j in (permutations(range(14),2) if search else [(12,13)]):
                    for t in ([2,3] if search else [2+int(name=='delay')]):
                        h=cache[u][:512,t:t+2]
                        val=np.mean((((h[:,:,i]-h[:,:,j])/np.sqrt(2)-y[2048:2560])/sd)**2)
                        if val<best:
                            best=val
                            config=u,i,j,t
            u,i,j,t=config
            h=cache[u][512:,t:t+2]
            target=y[2560:]
            if name=='shift':
                h=np.stack(core.rollout(x[2560:]*1.4,w,3,True)[1],1)[:,2:4]
                target=target*1.96
            out.writerow([seed,name,*config,*np.mean((((h[:,:,i]-h[:,:,j])/np.sqrt(2)-target)/sd)**2,0)])
