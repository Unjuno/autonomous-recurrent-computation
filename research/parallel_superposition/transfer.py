from runner import data, forward, jac, propose, np, csv, hashlib

def train(w,cols,draw,project=False):
    first=85
    def score(s):
        return np.mean(((forward(x[s],w)[0]-y[s])/sd)**2,0)
    for k in range(len(draw)+1):
        if k%5==0 and max(score(slice(2048,2560)))<=.01 and first==85:
            first=k
        if k==len(draw):
            break
        idx=draw[k]
        p,h,d=forward(x[idx],w)
        e=((p-y[idx])/sd)[:,cols].T.ravel()
        j=jac(h,d,sd,cols,np.broadcast_to(w,(3,14,14)))
        if k==0 or project:
            old=jac(h,d,sd,[0],np.broadcast_to(w,(3,14,14)))
            _,s,v=np.linalg.svd(old,full_matrices=False)
            v=v[s>1e-8*s[0]]
            new=j[-32:]
            b=new-(new@v.T)@v
            if k==0:
                r=((p-y[idx])/sd)[:,1]
                pred=np.linalg.norm(r+b@propose(r,b,.001*np.sum(new**2)/32,'GN'))/np.linalg.norm(r)
            if project:
                j=b
        if k==0:
            mu=np.clip(.001*np.sum(j*j)/len(e),1e-8,1e12)
        a=w+propose(e,j,mu,'GN').reshape(w.shape)
        if np.sum((((forward(x[idx],a)[0]-y[idx])/sd)[:,cols])**2)<e@e:
            w=a
            mu=max(1e-8,mu/2)
        else:
            mu=min(1e12,mu*4)
    return w,first,pred,score

if __name__=='__main__':
    with open('transfer.csv','w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('seed arm old_val first cumulative predictor old_test new_test sha256'.split())
        for seed in range(1010,1030):
            x,targets,w0,draw=data(seed)
            for arm in ['new','replay','unrelated','scratch','project']:
                y=targets[:,[int(arm=='unrelated'),3]]
                sd=y[:2048].std(0)
                pre=0 if arm=='scratch' else 40
                w=w0 if not pre else train(w0,[0],draw[:40])[0]
                old=np.mean(((forward(x[2048:2560],w)[0][:,0]-y[2048:2560,0])/sd[0])**2)
                w,k,p,score=train(w,[1] if arm in ('new','project') else [0,1],draw[40:],arm=='project')
                np.save(f'raw/b{seed}{arm}',w)
                out.writerow([seed,arm,old,k,k+pre,p,*score(slice(2560,None)),hashlib.sha256(w.tobytes()).hexdigest()])
