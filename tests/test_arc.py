import unittest
import numpy as np
from arc.core import activation, rollout, loss_grad, AdamState, SQRT2
from arc.constructions import square6, sum_product8, multiplex10
from arc.reward import assign, cost_matrix, v2_plans, select_plan


class TestARC(unittest.TestCase):
    def test_activation_identities(self):
        z = np.linspace(-0.5, 0.5, 129)
        a, _ = activation(z)
        b, _ = activation(-z)
        np.testing.assert_allclose(a-b, 2*z, atol=1e-15)
        np.testing.assert_allclose(a+b, z*z, atol=1e-15)

    def test_constructed_arithmetic(self):
        rng = np.random.default_rng(5)
        x = np.zeros((257, 14))
        x[:, :2] = rng.uniform(-1, 1, (257, 2))
        a, b = x[:, 0], x[:, 1]
        for w, count, target in [
            (square6(), 6, np.stack([a**(2**i) for i in range(6)], 1)),
            (sum_product8(), 8, np.stack([(a+b)/4, -a*b/256], 1)),
            (multiplex10(), 10, np.stack([(a if i % 2 == 0 else b)**(2**(i//2)) for i in range(8)], 1)),
        ]:
            self.assertEqual(np.count_nonzero(w), count)
            np.testing.assert_allclose(SQRT2*rollout(x, w, target.shape[1]), target, atol=1e-13, rtol=1e-12)

    def test_gradient(self):
        rng = np.random.default_rng(7)
        w = rng.normal(0, 0.15, (14, 14))
        x = rng.normal(0, 0.2, (5, 14))
        y = rng.normal(0, 0.3, (5, 2))
        times, iv = [0, 2], np.array([1.0, 2.0])
        direction = rng.normal(size=w.shape)
        direction /= np.linalg.norm(direction)
        eps = 1e-6
        _, g = loss_grad(x, y, w, 4, times, iv)
        a = loss_grad(x, y, w+eps*direction, 4, times, iv)[0]
        b = loss_grad(x, y, w-eps*direction, 4, times, iv)[0]
        self.assertAlmostEqual(float(np.sum(g*direction)), (a-b)/(2*eps), places=7)

    def test_reward_selection(self):
        rng = np.random.default_rng(9)
        w = rng.normal(0, 0.12, (14, 14))
        x = rng.normal(0, 0.15, (12, 14))
        y = rng.normal(0, 0.1, (12, 2))
        iv = np.ones(2)
        probe = (x[8:], y[8:])
        c = cost_matrix(rollout(probe[0], w, 4), probe[1], iv)
        self.assertEqual(len(set(assign(c))), 2)
        state = AdamState.zeros(w)
        snapshot = w.copy()
        plans = v2_plans(c, 2)
        result = select_plan(w, state, [(x[:4], y[:4]), (x[4:8], y[4:8])], probe, 4, iv, plans)
        np.testing.assert_array_equal(w, snapshot)
        np.testing.assert_array_equal(state.m, np.zeros_like(w))
        np.testing.assert_array_equal(state.v, np.zeros_like(w))
        self.assertEqual(state.step, 0)
        self.assertEqual(result.adam.step, 2)
        self.assertEqual(result.attempted_updates, 2*len(plans))
        self.assertEqual(result.scores[result.candidate], min(result.scores))


if __name__ == "__main__":
    unittest.main()
