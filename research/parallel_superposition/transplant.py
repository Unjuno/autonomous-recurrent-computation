from runner import data, core, np, csv
from verify import witness
from itertools import combinations

pairs=list(combinations(range(3,12),2))
def score(w,x,which,nuisance=False):
    donor=x.copy()
    cols=slice(1,3) if nuisance else slice(0,1)
    donor[:,cols]=np.roll(x[:,cols],1,axis=0)
    h=core.activation(x@w.T)[0]
    source=core.activation(donor@w.T)[0]
    y=donor[:,0,None]**np.array([2,4])
    result=[]
    for pair in which:
        a=h.copy()
        a[:,pair]=source[:,pair]
        result.append(np.mean(((core.rollout(a,w,2)-y)/sd)**2,0))
    return np.array(result)

with open('transplant.csv','w') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow('seed i j random_i random_j val val_count test2 test3 random2 random3 nuisance2 nuisance3 pass'.split())
    for seed in range(910,930):
        x,y,*_=data(seed)
        sd=y[:2048,[0,3]].std(0)
        val=x[2048:2560]
        for duplicate in [False,True]:
            a=score(witness(3,duplicate),val,pairs).max(1)
            assert (min(a)<=.01)==(not duplicate)
        w=np.load(f'raw/{seed}_3_GN.npy')
        a=score(w,val,pairs).max(1)
        best=pairs[np.argmin(a)]
        other=[pair for pair in pairs if pair!=best]
        random=other[np.random.default_rng(seed).integers(len(other))]
        t,r=score(w,x[2560:],[best,random])
        n=score(w,x[2560:],[best],True)[0]
        out.writerow([seed,*best,*random,min(a),sum(a<=.01),*t,*r,*n,int(max(t)<=.01<max(r))])
