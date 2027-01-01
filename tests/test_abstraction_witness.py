import unittest

import numpy as np

from arc.core import rollout
from research.weight_abstraction.witness import encode, weights


class TestAbstractionWitness(unittest.TestCase):
    def test_matched_statistics_and_identical_first_state(self):
        w, v = weights(), weights(flipped=True)
        np.testing.assert_array_equal(np.abs(w), np.abs(v))
        np.testing.assert_array_equal(w @ w.T, v @ v.T)
        x = np.random.default_rng(7).uniform(-0.5, 0.5, (512, 16))
        x[0] = -0.5
        x[0, 0] = 0.5
        h = encode(x)
        y, states, _ = rollout(h, w, 2, keep=True)
        z, altered, _ = rollout(h, v, 2, keep=True)
        np.testing.assert_array_equal(states[1], altered[1])
        squares = (x - x.mean(axis=1, keepdims=True))**2
        total = squares.sum(axis=1)
        scale = np.sqrt(2) / 128
        np.testing.assert_allclose(y[:, 1], scale * total, rtol=0, atol=1e-15)
        np.testing.assert_allclose(z[:, 1], scale * (total - 2*squares[:, 0]),
                                   rtol=0, atol=1e-15)

    def test_permutation_and_equal_mean_control(self):
        x = np.zeros((3, 16))
        x[0, :2] = [0.5, -0.5]
        x[1] = np.roll(x[0], 1)
        y = rollout(encode(x), weights(), 2)
        z = rollout(encode(x), weights(flipped=True), 2)
        np.testing.assert_array_equal(y[:, 0], 0)
        self.assertEqual(y[0, 1], y[1, 1])
        self.assertGreater(y[0, 1], y[2, 1])
        self.assertEqual(z[0, 1], 0)
        self.assertEqual(z[1, 1], y[1, 1])
