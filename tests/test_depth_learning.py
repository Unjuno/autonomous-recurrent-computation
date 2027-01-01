import unittest
import numpy as np
from arc.core import activation
from research.depth_learning import model
from research.depth_learning.train import direction


class TestDepthLearning(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(98)
        self.x = self.rng.integers(16, size=(7,8))
        self.y = np.arange(7)
        self.w = model.init(31,2).astype(float)

    def test_layout(self):
        code = model.CODE*.9375
        np.testing.assert_allclose(code @ code.T, 16*np.eye(16)-1)
        z,h,states = model.forward(self.w,self.x)
        self.assertEqual(len(h),81)
        for i,prep in enumerate(model.PREP):
            k = 8+prep
            np.testing.assert_array_equal(states[i],h[k][0])
            self.assertEqual(h[k][-1],5)
            self.assertEqual(len(h[k:k+15]),15)
            short = model.forward(self.w,self.x,i+1)[0]
            np.testing.assert_allclose(short,z[:i+1])
        self.assertTrue(all(b-a>=15 for a,b in zip(model.PREP,model.PREP[1:])))

    def test_reference(self):
        w = self.w.astype('f')
        z,h,s = model.forward(w,self.x)
        if model.LIB:
            lib = model.LIB
            try:
                model.LIB = None
                ref, history, states = model.forward(w,self.x)
            finally:
                model.LIB = lib
            np.testing.assert_allclose(z,ref,rtol=1e-4,atol=3e-5)
            np.testing.assert_allclose(s,states,atol=1e-5)
        h = np.zeros_like(s[0])
        for t in range(8):
            h[:, :4] += 7*model.BITS[self.x[:,t]]
            h = activation(h@w[0].T)[0]
        out = []
        for t in range(19):
            h = activation(h@w[1+t%6].T)[0]
            if t>=4:
                out.append((h[:,12]-h[:,13])/np.sqrt(2))
        d = ((np.array(out).T[:,None,:]-model.CODE[None]*.9375)**2).sum(-1)
        logits = -d/(2*.9375)
        np.testing.assert_allclose(logits-logits.mean(1,keepdims=True),z[0],atol=3e-5)

    def test_weight_gradient(self):
        z,h,_ = model.forward(self.w,self.x,3)
        d = self.rng.normal(size=self.w.shape)
        d /= np.linalg.norm(d)
        def ce(t):
            v = model.forward(self.w+t*d,self.x,3)[0]
            return (np.logaddexp.reduce(v,axis=2)-v[:,self.y,self.y]).mean()
        g = model.backward(self.w,h,direction(z,self.y,'mix'))
        self.assertAlmostEqual((ce(1e-5)-ce(-1e-5))/2e-5,(g*d).sum(),places=6)

    def test_guard(self):
        z = np.zeros((3,2,16))
        z[0,0,0] = 1
        z[0,1,1] = 1
        z[1,:,1] = 2
        y = np.zeros(2,int)
        a,b = [direction(z,y,r) for r in ('guard','mix')]
        np.testing.assert_allclose(a[0],b[0])
        self.assertTrue((a[1,:,0]<b[1,:,0]).all())
        np.testing.assert_allclose(a.sum(-1),0,atol=1e-7)

    def test_detached_regularizers(self):
        z,h,_ = model.forward(self.w,self.x,3)
        rows = np.arange(len(self.y))
        eps = 1.e-6
        rng = self.rng
        v = rng.normal(size=z.shape)
        def logsoft(a):
            return a-np.logaddexp.reduce(a,axis=-1,keepdims=True)
        p = np.exp(logsoft(z))
        def margin(a):
            masked = a.copy()
            masked[:,rows,self.y] = -np.inf
            return a[:,rows,self.y]-masked.max(-1)
        def obj(a,rule):
            logp = logsoft(a)
            ce = -logp[:,rows,self.y]
            if rule == 'settle':
                ce[1:] -= 2*(p[:-1]*logp[1:]).sum(-1)
            if rule == 'guard':
                good = z[:-1].argmax(-1)==self.y
                prev = margin(z)[:-1]
                aim = np.where(good,np.minimum(prev,.5),prev+.25)
                gap = np.maximum(0,aim-margin(a)[1:])
                ce[1:] += .5*np.where(gap<1,.5*gap**2,gap-.5)
                ce[1:] -= .75*good*(p[:-1]*logp[1:]).sum(-1)
            return ce.mean()
        for rule in ('guard','settle'):
            num = (obj(z+eps*v,rule)-obj(z-eps*v,rule))/(2*eps)
            self.assertAlmostEqual(num,(direction(z,self.y,rule)*v).sum(),places=6)
        prev = h[-18][0]
        def end(w):
            _,history,_ = model.forward(w,self.x,3)
            x,_,k = history[-1]
            return activation(x @ w[k].T)[0]
        def energy(w):
            return .25*np.mean((end(w)-prev)**2)/(np.mean(prev**2)+1e-4)
        adj = .5*(end(self.w)-prev)/(prev.size*(np.mean(prev**2)+1e-4))
        grad = model.backward(self.w,h,np.zeros_like(z),adj)
        d = rng.normal(size=self.w.shape)
        d /= np.linalg.norm(d)
        num = (energy(self.w+eps*d)-energy(self.w-eps*d))/(2*eps)
        self.assertAlmostEqual(num,(grad*d).sum(),places=5)

    def test_accelerated_update(self):
        if not model.LIB:
            self.skipTest("C acceleration not built")
        w = self.w.astype("f")
        g = self.rng.normal(size=w.shape).astype("f")
        lib = model.LIB
        def run():
            params = w.copy()
            m,v = np.zeros_like(w),np.zeros_like(w)
            for t in range(1,6):
                model.step(params,m,v,g,t,5,.1)
            return params,m,v
        fast = run()
        try:
            model.LIB = None
            slow = run()
        finally:
            model.LIB = lib
        for a,b in zip(fast,slow):
            np.testing.assert_allclose(a,b,atol=3e-7,rtol=3e-6)

    def test_single_sampler_and_ramp(self):
        z = self.rng.normal(size=(3,7,16))
        for n in (1,2,3):
            self.assertTrue((direction(z[:n],self.y,'sample')[:-1] == 0).all())
        dz = direction(z,self.y,'ramp')
        expected = .5*(direction(z,self.y,'guard')+direction(z,self.y,'mix'))
        np.testing.assert_allclose(dz, expected*np.array([.8,1,1.2])[:,None,None])

    def test_polish(self):
        from research.depth_learning.polish import refine
        z = self.rng.normal(size=(3,7,16))
        for mode in ('plain','pool','logit','protect'):
            dz = refine(z,self.y,16,mode)
            np.testing.assert_allclose(dz.sum(axis=2),0,atol=1e-12)
        z[1:] = z[:1]
        for mode in ('pool','logit','protect'):
            np.testing.assert_allclose(refine(z,self.y,16,mode),
                                       refine(z,self.y,0,mode),atol=1e-12)

    def test_detached_continuation(self):
        from research.depth_learning.polish import refine
        z = self.rng.normal(size=(3,7,16))
        z[0,0,0] = 10.
        z[0,1,0] = 10.
        d = self.rng.normal(size=z.shape)
        labels = self.y
        def logp(v):
            return v-np.logaddexp.reduce(v,axis=-1,keepdims=True)
        probs = np.exp(logp(z))
        target = probs.mean(0,keepdims=True)
        ok = (z[0].argmax(1)==labels)[None,:,None]
        center = lambda v: v-v.mean(axis=-1,keepdims=True)
        reference = center(z).mean(0,keepdims=True)
        def objective(v,mode):
            ce = -logp(v)[:,np.arange(7),labels]
            ce *= np.array([.75,1.,1.25])[:,None]
            reg = 0.
            if mode=='prefix':
                from research.depth_learning.readout import prefix_mean
                reg = -(np.exp(logp(prefix_mean(z)))*logp(v)).sum(-1)
            elif mode=='protect':
                reg = -(np.where(ok,probs[:1],.2*target)*logp(v)).sum(-1)
            elif mode=='pool':
                reg = -(target*logp(v)).sum(-1)
            elif mode=='logit':
                reg = .5*((center(v)-reference)**2).mean(axis=-1)
            return (ce+4*reg).mean()
        for mode in ('weighted','protect','pool','logit','prefix'):
            eps = 1.e-6
            num = (objective(z+d*eps,mode)-objective(z-d*eps,mode))/(2*eps)
            self.assertAlmostEqual(num,(refine(z,labels,4,mode)*d).sum(),places=6)

    def test_buffer_shapes(self):
        w = self.w.astype('f')
        with self.assertRaises(ValueError):
            model.step(w,w[:1],w.copy(),w.copy(),1,2)
        with self.assertRaises(ValueError):
            model.forward(w,self.x[:,:7])
        with self.assertRaises(ValueError):
            model.forward(w,self.x,0)

    def test_sections(self):
        from unittest.mock import patch
        from pathlib import Path
        raw = np.random.default_rng(87).integers(16,size=320000,dtype='u1')
        ids = np.empty(16,int)
        ids[np.argsort(-np.bincount(raw[:200000]),kind='stable')] = np.arange(16)
        with patch.object(Path,'read_bytes',return_value=raw.tobytes()), patch.object(
                model.hashlib,'sha256') as sha:
            sha.return_value.hexdigest.return_value = (
                '9b520ec64e1e21e5236e6c7dcfdf3823dcf2b77ce4725bb07002c2ec444cdfef')
            for start,kwargs in ((240000,{}),(260000,{'section':'fresh'}),(280000,{'section':'stress'}),(300000,{'section':'readout'}),(310000,{'section':'transfer'})):
                train,fit,val,test = model.corpus('ignored',**kwargs)
                self.assertEqual([len(a) for a in (train,fit,val,test)],[199992,2048,2048,8192])
                for section,at in zip((train,fit,val,test),(0,200000,220000,start)):
                    np.testing.assert_array_equal(section[0],ids[raw[at:at+9]])
                    j = at+len(section)-1
                    np.testing.assert_array_equal(section[-1],ids[raw[j:j+9]])
