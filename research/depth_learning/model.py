"""PS-ARC with one trajectory and nonoverlapping simplex readouts."""
import ctypes as ct
import hashlib
from pathlib import Path
import numpy as np
from arc.core import activation

PREP = (4, 22, 40, 58)
BITS = (2*((np.arange(16)[:, None] >> np.arange(4)) & 1)-1).astype('f')
CODE = (2*((((BITS+1)/2) @ ((BITS[1:]+1)/2).T) % 2)-1)/0.9375
ROOT = Path(__file__).resolve().parent
LIB = None
if (ROOT/'kernels.so').exists():
    LIB = ct.CDLL(str(ROOT/'kernels.so'))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    LIB.phi.argtypes = [ct.c_int, ptr, ptr]
    LIB.adam.argtypes = [ct.c_int]+[ptr]*4+[ct.c_float]*4
    LIB.phi.restype = LIB.adam.restype = None


def corpus(path, *, section='test', probe_size=2048):
    starts = dict(test=240000,fresh=260000,stress=280000,readout=300000,transfer=310000)
    start = starts[section]
    if not 1 <= probe_size <= 19992:
        raise ValueError('calibration windows must fit the reserved section')
    raw = Path(path).read_bytes()[:320000]
    if hashlib.sha256(raw).hexdigest() != '9b520ec64e1e21e5236e6c7dcfdf3823dcf2b77ce4725bb07002c2ec444cdfef':
        raise ValueError("unexpected corpus prefix")
    b = np.frombuffer(raw, 'u1')
    top = np.argsort(-np.bincount(b[:200000], minlength=256), kind='stable')[:15]
    ids = np.full(256, 15)
    ids[top] = np.arange(15)
    def split(i,j):
        return np.lib.stride_tricks.sliding_window_view(ids[b[i:j]], 9).copy()
    train, probe, val, test = [split(*p) for p in ((0,200000),(200000,220000),
                                                   (220000,240000),(start,start+8200))]
    return train, probe[:probe_size], val[:2048], test[:8192]


def init(width, seed):
    z = np.random.default_rng(9000+seed).normal(size=(7,width,width))
    return np.ascontiguousarray(np.linalg.qr(z)[0],dtype='f')


def forward(w, x, count=4, beta=7.):
    n = w.shape[-1]
    if n < 14 or w.shape != (7,n,n) or count not in (1,2,3,4):
        raise ValueError('expected seven square matrices of width >=14 and 1-4 exits')
    if x.ndim!=2 or x.shape[1]!=8 or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=16:
        raise ValueError('expected eight input ids in [0,15] per window')
    h = np.zeros((len(x), n),w.dtype)
    history, reads, states = [], [], []
    for t in range(23+PREP[count-1]):
        k = 0 if t < 8 else 1+(t-8)%6
        if t < 8:
            h = h.copy()
            h[:,:4] += beta*BITS[x[:,t]]
        offset = t-12
        if offset>=0 and offset%18==0:
            states.append(h)
        old = h
        h = h @ w[k].T
        if LIB and w.dtype == np.float32:
            d = np.empty_like(h)
            LIB.phi(h.size,h,d)
        else:
            h,d = activation(h)
        history.append((old,d,k))
        if offset>=0 and offset%18<15:
            reads.append((h[:,12]-h[:,13])*(2**-.5))
    out = np.stack(reads).reshape(count,15,len(x)).transpose(0,2,1)
    return out @ CODE.T, history, np.array(states)


def backward(w, history, dz, terminal=None):
    direct = dz @ CODE * (2**-.5)
    g = np.zeros_like(w)
    adj = np.zeros_like(history[0][0]) if terminal is None else terminal.copy()
    for t in reversed(range(len(history))):
        old,d,k = history[t]
        j,i = divmod(t-12,18)
        if j>=0 and i<15:
            adj[:,12] += direct[j,:,i]
            adj[:,13] -= direct[j,:,i]
        adj *= d
        g[k] += adj.T @ old
        if t:
            adj = adj @ w[k]
    return g


def step(w,m,v,g,t,total,scale=1.):
    if any(a.shape != w.shape or a.dtype != w.dtype for a in (m,v,g)):
        raise ValueError('Adam buffers must match parameter shape and type')
    if any(not a.flags.writeable for a in (w,m,v)):
        raise ValueError('parameters and moments must be writable')
    if w.size >= 2**31:
        raise ValueError('kernel length must fit in a signed int')
    norm = float(np.linalg.norm(g))
    if not np.isfinite(norm):
        raise FloatingPointError("non-finite gradient")
    clip = 1/max(1,norm)
    lr = .0001 + .00045*(1+np.cos(np.pi*(t-1)/max(total-1,1)))
    lr *= scale
    a,b = lr/(1-.9**t), 1/(1-.999**t)
    if LIB and w.dtype == np.float32:
        LIB.adam(w.size,w,m,v,g,clip,lr,a,b)
    else:
        g *= clip
        m[:] = .9*m+.1*g
        v[:] = .999*v+.001*g*g
        w[:] = (1-.01*lr)*w-a*m/(np.sqrt(b*v)+1.e-8)
