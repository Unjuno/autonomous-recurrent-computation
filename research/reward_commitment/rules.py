"""Extracted reward-only pilot rules. Full trainer in research archive."""
import numpy as np
GRID=(128,256,512,1024)
def duration_fit(j0,j1,j2,c):
    d1,d2=j0-j1,j1-j2
    if d1>1e-12 and d2>1e-12 and d2<d1:
        k=-np.log(d2/d1)/64
        values=[float(-np.expm1(-k*l)/(l+c)) for l in GRID]
        return GRID[int(np.argmax(values))],float(k),'exponential',values
    if d1>1e-12 and d2>=d1:return 512,None,'increasing',None
    return 128,None,'invalid_fit',None

def fit_screen(x,y):
    a,b=x[:,:2].T
    F=np.stack([np.ones(len(a)),a,b,a*a,a*b,b*b,a**3,a*a*b,a*b*b,b**3],axis=1)
    coef=np.linalg.lstsq(F,y,rcond=None)[0]
    norm=np.linalg.norm(y,axis=0)
    error=np.linalg.norm(F@coef-y,axis=0)/np.maximum(norm,1e-30)
    jet=np.linalg.norm(coef[:3],axis=0)
    scale=np.maximum(1.,np.linalg.norm(coef,axis=0))
    mask=(error<1e-10)&(jet<=1e-10*scale)&(norm>1e-12)
    return mask,dict(coef=coef.tolist(),relative_fit_error=error.tolist(),constant_and_linear_norm=jet.tolist(),masked_teachers=(np.flatnonzero(mask)+1).tolist())
