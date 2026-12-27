import sys, time, torch
sys.path.insert(0, '.')
from arc_lm_v1 import TFTeacher
from arc_step_lm_v1 import ARCStepLM
V=256
dev=torch.device('cuda')
x=torch.randint(0,V,(1,64),device=dev)
step=ARCStepLM(V,width=1024,inner_steps=2,seed=0).to(dev).eval()
tf=TFTeacher(V,d=384,heads=6,layers=2,ff=1024,ctx=64).to(dev).eval()
gs=torch.cuda.CUDAGraph()
with torch.cuda.graph(gs):
    with torch.no_grad(): sy=step(x)
torch.cuda.synchronize()
print('step captured', sy.shape)
gt=torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(gt):
        with torch.no_grad(): ty=tf(x)
    torch.cuda.synchronize()
    print('tf captured', ty.shape)
except Exception as e:
    print('tf capture failed:', repr(e)[:500])
PY