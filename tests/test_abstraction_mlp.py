import unittest
import numpy as np
from research.weight_abstraction.mlp import fit, predict, jacobian, matrices, _gradients


class TestAbstractionMLP(unittest.TestCase):
    def test_predict_one_coordinate_and_suppress_others(self):
        rng = np.random.default_rng(9)
        x = rng.standard_normal((2400, 16), dtype=np.float32)
        y = x[:, 0]
        batches = np.vstack([rng.permutation(2000).reshape(20, 100) for _ in range(10)])
        start = fit(x[:2000], y[:2000], [], seed=5)
        end = fit(x[:2000], y[:2000], batches, seed=5)
        self.assertTrue(all(p.dtype == np.float32 for p in end))
        self.assertEqual([w.shape for w in matrices(end)], [(64, 16), (64, 64)])
        losses = [np.mean((predict(p, x[2000:]) - y[2000:])**2) for p in (start, end)]
        self.assertLess(losses[1], 0.1 * losses[0])
        self.assertLess(losses[1], 0.1)

    def test_finite_differences(self):
        # Use FP64 only here to distinguish calculus errors from cancellation.
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(8, 16)), rng.normal(size=8)
        params = tuple(p.astype(float) for p in fit(x, y, [], seed=1))
        eps = 1e-6
        dx = rng.normal(size=x.shape)
        diff = predict(params, x + eps*dx) - predict(params, x - eps*dx)
        np.testing.assert_allclose(diff/(2*eps), (jacobian(params, x)*dx).sum(1), atol=1e-8)
        direction = [rng.normal(size=p.shape) for p in params]

        def loss(step):
            shifted = [p + step*d for p, d in zip(params, direction)]
            return np.mean((predict(shifted, x) - y)**2)

        analytic = sum((d*g).sum() for d, g in zip(direction, _gradients(params, x, y)))
        self.assertAlmostEqual((loss(eps) - loss(-eps))/(2*eps), analytic, places=6)


if __name__ == "__main__":
    unittest.main()
