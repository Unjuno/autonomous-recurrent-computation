import csv,numpy as np
def read(file):
    return list(csv.DictReader(open(file+'.csv')))
rows=read('transfer')
for arm in ['scratch','replay','new','unrelated','project']:
    a=np.array([[float(r[k]) for k in ['first','old_test','new_test','old_val','predictor']] for r in rows if r['arm']==arm])
    k=a[:,0]
    if arm=='scratch':
        ref=k
    print(arm,'median, censored, final pass, old prepass, wins, reduction, predictor corr',np.median(k),sum(k==85),sum(a[:,1:3].max(1)<=.01),sum(a[:,3]<=.01),sum(k<ref),np.median(1-k/ref),np.corrcoef(a[:,4],k)[0,1] if k.std() else None)
    if arm=='replay':
        print('paired',k,ref,'median CI',np.sort(1-k/ref)[[5,14]])
for name in ['fixed','input','output','both','delay','shift']:
    a=[max(float(r['nmse2']),float(r['nmse3'])) for r in read('io') if r['condition']==name]
    print(name,sum(v<=.01 for v in a),np.median(a))
for arm in ['project','guard','replay']:
    a=np.array([[float(r[k]) for k in ['linear','remainder','outside','initial_guard','calls','passed','old','new']] for r in read('curvature') if r['arm']==arm])
    print(arm,np.median(a,0),sum(a[:,1]>a[:,0]),sum(a[:,3]>.01),sum(a[:,5]),sum(a[:,6]<=.01),sum(a[:,7]<=.01))
