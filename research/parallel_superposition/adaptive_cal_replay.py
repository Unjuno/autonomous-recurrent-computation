from adaptive_precision import *
a=[]
for task in TASKS:
    for seed in range(2301,2304):
        a+=fit(seed,task,'low',np.float16,float('inf'),cal=True)
ref=list(csv.DictReader(open('adaptive_calibration.csv')))
assert len(a)==len(ref)
for z,q in zip(a,ref):
    assert all(str(v)==q[k] for k,v in z.items()),(z,q)
print('calibration repeat',len(a),'rows exactly matched')
