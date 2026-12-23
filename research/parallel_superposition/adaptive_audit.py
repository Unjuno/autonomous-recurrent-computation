import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from adaptive_precision import *
def audit():
    rows=[]
    for task in TASKS:
      for seed in range(2401,2409):
        x,y,w0,_=setup(seed,task);sd=y[:2048].std(0)
        wf=np.load(f'raw/adaptive_float16_{task}_{seed}_low.npy')
        rng=np.random.default_rng([seed,8401,0 if task=='S' else 1])
        for stage,w in [('initial',w0),('final_low',wf)]:
          for i in range(8):
            u,v=rng.uniform(-.5,.5,(2,PROBE));xx=np.zeros((PROBE,N));xx[:,0]=u;xx[:,1]=-u
            if task=='S':xx[:,8]=v;yy=np.stack([u*u,u**4],1)
            else:xx[:,6]=v;xx[:,7]=-v;yy=np.stack([u*u,v*v],1)
            p,h,d,_,last=trace(xx,w,np.float16)
            S,R,s,pred,obs=detect(xx,yy,w,sd,p,h,d,last,np.float16,True)
            oracle=trace(xx,w,np.float16,range(T),False)
            selected=sorted(np.argsort(-s,kind='stable')[:math.ceil(.2*T)].tolist())
            random=sorted(rng.choice(T,len(selected),replace=False).tolist())
            a=float(rms((trace(xx,w,np.float16,selected,False)-oracle)/sd))
            b=float(rms((trace(xx,w,np.float16,random,False)-oracle)/sd))
            rows.append(dict(seed=seed,task=task,stage=stage,probe=i,ordinary=obs,selected=a,random=b,risk=S,relative=R,predicted=pred,selected_slots=';'.join(str(q+1) for q in selected),random_slots=';'.join(str(q+1) for q in random)))
    write_csv('adaptive_slot_audit.csv',rows)

def verify_and_archive():
    rows=list(csv.DictReader(open('adaptive_runs.csv')))
    assert len(rows)==106
    weights={}
    for task in TASKS:weights[f'witness_{task}']=np.load('raw/signal_ring.npy') if task=='S' else independent_witness()
    # Calibration initial and final arrays are separate (calibration doesn't save W in initial implementation; trajectories retained in CSV).
    for r in rows:
        seed=int(r['seed']);task=r['task'];key=f"{r['precision']}_{task}_{seed}_{r['mode']}"
        w=np.load('raw/adaptive_'+key+'.npy')
        weights['final_'+key]=w
        weights[f'initial_{task}_{seed}']=setup(seed,task)[2]
    for task in TASKS:
      for seed in range(2301,2304):
        weights[f'initial_{task}_{seed}']=setup(seed,task)[2]
        weights[f'final_cal_{task}_{seed}']=np.load(f'raw/adaptive_cal_{task}_{seed}.npy')
    a=io.BytesIO();np.savez_compressed(a,**weights);enc=base64.encodebytes(a.getvalue())
    open('adaptive_weights.npz.b64','wb').write(enc)
    ver=[]
    with np.load(io.BytesIO(base64.decodebytes(enc)),allow_pickle=False) as z:
      for r in rows:
        seed=int(r['seed']);task=r['task'];key=f"{r['precision']}_{task}_{seed}_{r['mode']}"
        w=z['final_'+key]
        assert hashlib.sha256(w.tobytes()).hexdigest()==r['sha256']
        x,y,w0,_=setup(seed,task);assert np.array_equal(w0,z[f'initial_{task}_{seed}'])
        sd=y[:2048].std(0);dtype=np.float16 if r['precision']=='float16' else np.float32
        actual,hs,_=core.rollout(x[2560:].astype(dtype),w.astype(dtype),T,True)
        q=np.stack([(h[:,12]-h[:,13])/np.sqrt(dtype(2)) for h in hs[-2:]],1).astype(np.float64)
        nmse=np.mean(((q-y[2560:])/sd)**2,axis=0)
        literal=np.mean(((actual[:,-2:]-y[2560:])/sd)**2,axis=0)
        expect=np.asarray([float(r['normal1']),float(r['normal2'])])
        assert np.allclose(nmse,expect,rtol=0,atol=1e-14)
        ver.append(dict(seed=seed,task=task,mode=r['mode'],precision=r['precision'],hash_match=1,normal1=nmse[0],normal2=nmse[1],max_record_difference=np.max(abs(nmse-expect)),literal_core1=literal[0],literal_core2=literal[1],literal_pass=int(max(literal)<=.01)))
    write_csv('adaptive_verification.csv',ver)
    events=list(csv.DictReader(open('adaptive_events.csv')))
    groups={}
    for r in events:groups.setdefault((r['precision'],r['task'],r['seed'],r['mode']),[]).append(r)
    schedules={}
    for r in rows:
        key=(r['precision'],r['task'],r['seed'],r['mode']);a=groups[key]
        assert len(a)==ATTEMPTS
        slots=[int(e['nslots']) for e in a]
        assert sum(slots)*B==int(r['high_state_steps'])
        assert all(x==0 for x in slots[SWITCH:])
        assert sum(v>0 for v in slots)==int(r['high_attempts'])
        if r['mode'].startswith('adapt'):assert int(r['high_attempts'])<=CAP
        schedules[key]=slots
    for task in TASKS:
      for seed in range(2401,2409):
        pre=('float16',task,str(seed))
        assert sum(schedules[pre+('adapt_update',)])==sum(schedules[pre+('periodic_update',)])
        assert schedules[pre+('adapt_time',)]==schedules[pre+('random_time',)]
    print('verified',len(ver),'hashes, scores and schedules',flush=True)
if __name__=='__main__':
    audit();verify_and_archive()
