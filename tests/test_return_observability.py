import unittest
import numpy as np

from arc.core import SQRT2, rollout
from research.return_observability.experiment import MASKS, STEP_BUDGET, schedule, evaluate
from research.return_observability.witness import encode, weights, reference, decode


class TestReturnObservability(unittest.TestCase):
    def test_flow_and_invariant(self):
        a, b, p = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(-1, 1, 13),
                              [0, 0.125, 0.5])
        x = encode(a, b, p)
        for g in (0, 0.25, 0.5, 0.9, 1):
            w = weights(feedback=g)
            out, states, _ = rollout(x, w, 64, keep=True)
            truth = reference(a.ravel(), b.ravel(), p.ravel(), 64, feedback=g)
            np.testing.assert_allclose(out, truth, atol=2e-13, rtol=0)
            for h in states:
                self.assertLessEqual(np.abs(h @ w.T).max(), 0.5 + 2e-13)
                q = h[:, 1] + (h[:, 12] - h[:, 13])/SQRT2
                total = q + h[:, 4] - h[:, 5] - h[:, 6] + h[:, 7] + h[:, 8] - h[:, 9]
                np.testing.assert_allclose(total, p.ravel(), atol=2e-13, rtol=0)

    def test_replay_from_four_samples(self):
        rng = np.random.default_rng(42)
        n = 512
        x = encode(*rng.uniform(-1, 1, (2, n)), rng.uniform(0.125, 0.5, n))
        for g in (0, 0.25, 0.5, 0.9):
            w = weights(feedback=g)
            y = rollout(x, w, 56)
            trace = y[:, :7].copy()
            trace[:, [0, 3, 5]] = np.nan
            initial = decode(trace, feedback=g)
            np.testing.assert_allclose(initial, x[:, [0, 10, 1]], atol=2e-10, rtol=0)
            replay = rollout(encode(*initial.T), w, 56)
            np.testing.assert_allclose(replay[:, 7:], y[:, 7:], atol=2e-10, rtol=0)

    def test_seventh_step_and_feedback(self):
        p = np.linspace(0.125, 0.5, 128)
        pair = encode(1, np.array([[-1], [1]]), p)
        for g in (0, 0.25, 0.5, 0.9, 1):
            y = rollout(pair, weights(feedback=g), 56)
            lo, hi = np.split(y, 2)
            np.testing.assert_allclose(lo[:, :6], hi[:, :6], atol=1e-14, rtol=0)
            r = 1 - g
            np.testing.assert_allclose(hi[:, 6] - lo[:, 6], r**3*(1+r)*p/2,
                                       atol=1e-14, rtol=0)
            if g == 1:
                np.testing.assert_array_equal(lo, hi)
                self.assertTrue(np.isnan(decode(y, feedback=g)).all())
            else:
                np.testing.assert_allclose(decode(y, feedback=g), pair[:, [0, 10, 1]],
                                           atol=2e-10, rtol=0)

    def test_exchange_only_stored_coordinate_pair_at_step_four(self):
        p = np.linspace(0.125, 0.5, 128)
        pair = encode(1, np.array([[-1], [1]]), p)
        w = weights()
        y, states, _ = rollout(pair, w, 7, keep=True)
        swapped = states[4].copy()
        swapped[:, 10:12] = np.roll(swapped[:, 10:12], len(p), axis=0)
        new = rollout(swapped, w, 3)
        np.testing.assert_allclose(new[:, :2], y[:, 4:6], atol=1e-14, rtol=0)
        np.testing.assert_allclose(new[:, 2], np.roll(y[:, 6], len(p)), atol=1e-14, rtol=0)
        # Removing the stored component instead puts the last output halfway.
        swapped[:, 10:12] = 0
        erased = rollout(swapped, w, 3)
        np.testing.assert_allclose(erased[:, 2], np.tile(p/2, 2), atol=1e-14, rtol=0)

    def test_weak_payload_and_roundoff(self):
        a, b = np.meshgrid(*[np.linspace(-1, 1, 65)]*2)
        for dtype in (np.float32, np.float64):
            for p in (0, 1e-6, 1e-4, 0.125, 0.5):
                x = encode(a, b, p, dtype=dtype)
                y = rollout(x, weights(dtype), 7)
                result = decode(y)
                if p < 1e-5:
                    self.assertTrue(np.isnan(result).all())
                else:
                    tol = 2e-6/p if dtype == np.float32 else 1e-14/p
                    np.testing.assert_allclose(result, x[:, [0, 10, 1]], atol=tol, rtol=0)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            encode(0, 1.1, 0.25)
        with self.assertRaises(ValueError):
            weights(feedback=-0.01)
        with self.assertRaises(ValueError):
            decode(np.ones((1, 6)))
        with self.assertRaises(ValueError):
            decode(np.ones((1, 7)), floor=0)

    def test_metrics_on_exact_solution_and_zero_predictor(self):
        for g in (0, 0.5):
            metrics = evaluate(weights(feedback=g), feedback=g)
            self.assertLess(max(metrics.values()), 1e-23)
            zero = evaluate(np.zeros((14, 14)), feedback=g)
            self.assertEqual(zero.pop("leak"), 0)
            self.assertEqual(set(zero.values()), {1.0})

    def test_budget_and_teacher_indices(self):
        for mask in MASKS:
            plan = schedule(mask)
            self.assertEqual(sum(t for t, _ in plan), STEP_BUDGET)
            for t, ix in plan:
                self.assertTrue(0 <= min(ix) <= max(ix) < t)
                self.assertEqual(len(ix), len(set(ix)))
            if mask in ("rotate7", "anchor7"):
                self.assertEqual(set(np.concatenate([ix for _, ix in plan])), set(range(7)))
                self.assertEqual(sum(len(ix) for _, ix in plan), 10000)


if __name__ == "__main__":
    unittest.main()
