import unittest
import numpy as np
from research.loop_roles.study import CODE, grammar, forward, gradient
from research.loop_roles.probe import contrasts, derivatives, roles
from research.loop_roles.lesion import loss
from research.loop_roles.report import switching


class TestLoopRoles(unittest.TestCase):
    def test_code_and_splits(self):
        np.testing.assert_allclose((CODE*.9375) @ (CODE*.9375).T, 16*np.eye(16)-1)
        for hard in (False, True):
            a,b = grammar(hard)
            self.assertEqual((len(a),len(b)), (3072,1024))
            by_input = {tuple(row[:8]):row[8] for row in b}
            self.assertFalse(any(tuple(row[:8]) in by_input for row in a))
            for row in b:
                for j,mask,label in [(2,1,2),(6,1,1),(6,3 if hard else 2,0)]:
                    x = row[:8].copy()
                    x[j] ^= mask
                    self.assertEqual(by_input[tuple(x)], row[8]^label)

    def test_gradients_and_resume(self):
        rng = np.random.default_rng(10)
        x = grammar()[1][::85]
        for k in (1,6):
            w = np.linalg.qr(rng.normal(size=(k+1,32,32)))[0]
            y,h = forward(w,x,12,keep=True)
            d = rng.normal(size=w.shape)
            d /= np.linalg.norm(d)
            def obj(s):
                return loss(forward(w+s*d,x,12)[0], x[:,8])*np.log(2)
            self.assertAlmostEqual((obj(1e-5)-obj(-1e-5))/2e-5,
                                   (gradient(w,x,12)*d).sum(), places=5)
            c = contrasts('grammar')
            g = derivatives(w,h,c)
            for t in [0,1,6,12]:
                state = h[t+7][1]
                def out(v):
                    return forward(w,x,12,t+8,v)[0]
                np.testing.assert_allclose(out(state),y)
                v = rng.normal(size=state.shape)
                diff = (out(state+1e-6*v)-out(state-1e-6*v)) @ c.T/2e-6
                np.testing.assert_allclose(diff.T,(g[t]*v).sum(-1),atol=2e-5,rtol=1e-5)

    def test_opposite_selectivity(self):
        s = np.array([[[2.,1.,1.],[1.,1.,2.]],[[1.,1.,1.],[2.,1.,2.]]])
        np.testing.assert_array_equal(switching(roles(s)),[True,False,False])
