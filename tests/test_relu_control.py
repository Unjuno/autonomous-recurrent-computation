import unittest
import numpy as np
from research.weight_abstraction.relu_control import row_metrics, run


class TestReluControl(unittest.TestCase):
    def test_known_rows(self):
        np.testing.assert_allclose(row_metrics(np.eye(4)), [0, 0.75, 0], atol=1e-14)
        w = np.array([[1, 1, -1, -1], [-1, -1, 1, 1]])
        np.testing.assert_allclose(row_metrics(w), [1, 0, -1], atol=1e-14)

    def test_same_function_different_next_layer_geometry(self):
        errors, before, after = run()
        np.testing.assert_allclose(errors, 0, atol=1e-12)
        np.testing.assert_allclose(before[0], after[0], atol=1e-14, rtol=0)
        self.assertTrue(np.all(np.abs(after[1] - before[1]) > 1e-3))


if __name__ == "__main__":
    unittest.main()
