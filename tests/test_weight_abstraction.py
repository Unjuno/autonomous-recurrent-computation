import unittest
import numpy as np

from arc.core import rollout
from research.weight_abstraction.probe import perturbations
from research.weight_abstraction.timing import center, objective
from research.weight_abstraction.analyze import (
    assoc, corr_verdict, delta, treatment_verdict,
)
from research.weight_abstraction.experiment import (
    arc_jacobian, dataset, evaluate, intervene, jobs_for, row_metrics, target,
)


class TestWeightAbstraction(unittest.TestCase):
    def test_signed_gradient_and_permutations(self):
        rng = np.random.default_rng(11)
        x = rng.uniform(-0.5, 0.5, (12, 16))
        d = rng.normal(size=x.shape)
        w = rng.normal(size=(16, 16)) / 4
        for t in (1, 2, 3):
            y = rollout(x + 1e-6*d, w, t) - rollout(x - 1e-6*d, w, t)
            analytic = np.sum(arc_jacobian(w, x, t)*d, axis=1)
            np.testing.assert_allclose(analytic, y[:, -1]/2e-6, atol=1e-8)

    def test_task_and_scores(self):
        _, batches, data = dataset(47)
        x, order, shifted, narrow = data
        for epoch in batches.reshape(8, -1):
            np.testing.assert_array_equal(np.sort(epoch), np.arange(10000))
        np.testing.assert_array_equal(np.sort(order, axis=1),
                                      np.broadcast_to(np.arange(16), order.shape))
        np.testing.assert_allclose(narrow.mean(1), x.mean(1), atol=1e-7)
        np.testing.assert_allclose(x.var(1), 4*narrow.var(1), atol=1e-7)
        np.testing.assert_allclose(x.var(1), shifted.var(1), atol=1e-7)
        exact = evaluate(data, "spread", lambda z: target(z, "spread"),
                         lambda z: (z - z.mean(1, keepdims=True))/2)
        np.testing.assert_allclose([exact[k] for k in ("iid", "ood")], 1)
        self.assertLess(max(exact[k] for k in ("grad_mse", "perm_mse", "pair_mse")), 1e-11)

    def test_interventions(self):
        rng = np.random.default_rng(1)
        w = rng.normal(size=(16, 16))
        copy = w.copy()
        equal = intervene(w, "equalize", rng)
        sham = intervene(w, "sham", rng)
        for new in (equal, sham):
            np.testing.assert_allclose(np.linalg.norm(new, axis=1), np.linalg.norm(w, axis=1))
        np.testing.assert_allclose(np.linalg.norm(equal-w, axis=1),
                                   np.linalg.norm(sham-w, axis=1), atol=1e-14)
        self.assertGreater(row_metrics(equal)[0], row_metrics(w)[0])
        np.testing.assert_array_equal(copy, w)

    def test_projection(self):
        rng = np.random.default_rng(15)
        w = rng.normal(size=(16, 16)) / 4
        x = rng.normal(size=(100, 16))
        for arm, axis in (("block_mean", np.ones(16)), ("block_contrast", (-1.)**np.arange(16))):
            v = intervene(w, arm, rng)
            np.testing.assert_allclose(v @ axis, 0, atol=1e-14)
            np.testing.assert_allclose(rollout(x, v, 4), rollout(x+axis, v, 4), atol=1e-14)

    def test_centering_and_backward_pass(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(32, 16)) / 4
        w = rng.normal(size=(16, 16)) / 4
        d = rng.normal(size=w.shape)
        y = target(x, "spread")
        for repeated in (True, False):
            loss, gradient = objective(x, y, w, repeated)
            self.assertAlmostEqual(loss, objective(x+0.25, y, w, repeated)[0], places=12)
            plus = objective(x, y, w+1e-6*d, repeated)[0]
            minus = objective(x, y, w-1e-6*d, repeated)[0]
            self.assertAlmostEqual((plus-minus)/2e-6, (gradient*d).sum(), places=7)
        first, *rest = rollout(center(x), w, 3).T
        every = rollout(x, center(w), 3)
        np.testing.assert_allclose(first, every[:, 0], atol=1e-14)
        self.assertGreater(np.linalg.norm(rest[-1]-every[:, 2]), 1e-5)

    def test_component_swap(self):
        h = np.random.default_rng(4).normal(size=(100, 16))
        swap, plus, minus = perturbations(h)
        np.testing.assert_allclose(swap.mean(1), np.roll(h.mean(1), 50), atol=1e-14)
        np.testing.assert_allclose(center(swap), center(h), atol=1e-14)
        for control in (plus, minus):
            np.testing.assert_allclose(control.mean(1), h.mean(1), atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(control-h, axis=1),
                                       np.linalg.norm(swap-h, axis=1), atol=1e-14)

    def test_statistics_and_decisions(self):
        x = np.arange(30.)
        ids = np.random.default_rng(17).integers(30, size=(256, 30))
        np.testing.assert_allclose(assoc(x, -x, ids), -1)
        np.testing.assert_allclose(delta(x, x-2, ids), 2)
        self.assertEqual(corr_verdict([0.5, 0.01, 0.82]), "PASS")
        self.assertEqual(corr_verdict([0.4, 0.1, 0.7]), "UNCERTAIN")
        self.assertEqual(corr_verdict([-0.2, -0.5, 0]), "FAIL")
        good, bad, mixed = [1, 0.5, 2], [-1, -2, -0.5], [0, -1, 1]
        self.assertEqual(treatment_verdict([good], [good]), "PASS")
        self.assertEqual(treatment_verdict([mixed], [bad]), "UNCERTAIN")
        self.assertEqual(treatment_verdict([good], [good, bad]), "FAIL")
        for kind, size in (("arc", 270), ("mlp", 90), ("followup", 330)):
            self.assertEqual(len(set(jobs_for(kind))), size)
