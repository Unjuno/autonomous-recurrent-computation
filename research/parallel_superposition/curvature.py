from runner import data, np, jac, propose, forward, csv, hashlib
import transfer as b

def diagnose(w,arm):
    calls=violations=accepted=0
    for k,idx in enumerate(draw[40:]):
        p,h,d=forward(x[idx],w)
        j=jac(h,d,b.sd,[0,1],np.broadcast_to(w,(3,14,14)))
        e=((p-b.y[idx])/b.sd).T.ravel()
        old=j[:32]
        if arm!='replay':
            _,s,v=np.linalg.svd(old,full_matrices=False)
            v=v[s>s[0]*1e-8]
            j=j[32:]-(j[32:]@v.T)@v
            e=e[32:]
        if not k:
            mu=np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12)
        step=propose(e,j,mu,'GN')
        for scale in range(9 if arm=='guard' else 1):
            cand=w+step.reshape(14,14)/2**scale
            q=forward(x[idx],cand)[0]
            guard=np.mean(((forward(x[:128],cand)[0][:,0]-b.y[:128,0])/b.sd[0])**2)
            if not k and not scale:
                linear=old@step
                actual=(q[:,0]-p[:,0])/b.sd[0]
                outside=np.setdiff1d(np.arange(128),idx)
                change=(forward(x[outside],cand)[0][:,0]-forward(x[outside],w)[0][:,0])/b.sd[0]
                stats=[np.mean(a*a)**.5 for a in [linear,actual-linear,change]]+[guard]
            calls+=1
            violations+=int(guard>.01)
            err=((q-b.y[idx])/b.sd).T.ravel()[-len(e):]
            if err@err<e@e and (arm!='guard' or guard<=.01):
                w=cand
                accepted+=1
                mu=max(1e-8,mu*.5)
                break
        else:
            mu=min(1e12,mu*4)
    test=np.mean(((forward(x[2560:],w)[0]-b.y[2560:])/b.sd)**2,0)
    np.save(f'raw/c{seed}{arm}',w)
    return [seed,arm,*stats,calls,violations,accepted,*test,int(max(test)<=.01),hashlib.sha256(w.tobytes()).hexdigest()]

with open('curvature.csv','w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow('seed arm linear remainder outside initial_guard calls violations accepted old new passed sha256'.split())
    for seed in range(1110,1130):
        x,y,w0,draw=data(seed)
        b.x=x
        b.y=y[:,[0,3]]
        b.sd=b.y[:2048].std(0)
        pre=b.train(w0,[0],draw[:40])[0]
        for arm in ['project','guard','replay']:
            out.writerow(diagnose(pre,arm))
