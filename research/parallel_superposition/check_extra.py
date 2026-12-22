from verify import sim, np, hashlib,csv
for name,prefix,keys in [('transfer','b',['old_test','new_test']),('curvature','c',['old','new'])]:
    for row in csv.DictReader(open(name+'.csv')):
        seed,arm=row['seed'],row['arm']
        w=np.load(f'raw/{prefix}{seed}{arm}.npy')
        assert hashlib.sha256(w.tobytes()).hexdigest()==row['sha256']
        x=np.zeros((4608,14))
        x[:,:3]=np.random.default_rng(int(seed)).uniform(-.5,.5,(4608,3))
        y=np.stack([x[:,int(arm=='unrelated')]**2,x[:,0]**4],1)
        score=np.mean(((sim(x[2560:],w)-y[2560:])/y[:2048].std(0))**2,0)
        assert np.allclose(score,[float(row[k]) for k in keys],atol=1e-12,rtol=1e-9)
print('160 additional endpoints verified')
