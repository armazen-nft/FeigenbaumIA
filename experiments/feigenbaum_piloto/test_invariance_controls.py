"""Controle negativo da invariância de escala e controle de inserção."""
import unittest

import numpy as np

from benchmark_feigenbaum import DELTA, INPUT, PRUNE, SPAWN, WIDTH, Layer, MLP


class InvarianceControls(unittest.TestCase):
    def inputs(self):
        x = np.zeros((7, INPUT))
        x[:, 0] = [-3, -1, 0, 1, 2, 3, 5]
        return x

    def test_same_logits_can_cross_both_policy_thresholds(self):
        x = self.inputs()
        entropies, logits = [], []
        for scale in (1 / DELTA, 1, DELTA):
            model = MLP(seed=0, depth=1, divisor=DELTA)
            model.stem.w.fill(0)
            model.stem.b.fill(0)
            model.stem.w[0, 0], model.stem.b[0] = 1, 3
            layer = model.hidden[0]
            layer.w.fill(0)
            layer.b.fill(0)
            layer.w[0, 0], layer.b[0] = scale / 4, 2.25 * scale
            model.head.w.fill(0)
            model.head.w[0, 0] = 1 / scale
            model.head.b[:] = (0.2, 0)
            logits.append(model.forward(x, training=True)[0])
            entropies.append(layer.entropy)
        for y in logits:
            np.testing.assert_allclose(y, logits[1], rtol=0, atol=1e-13)
        lo, mid, hi = entropies
        self.assertGreater(lo, SPAWN)
        self.assertTrue(PRUNE < mid < SPAWN)
        self.assertLess(hi, PRUNE)
        # Cruzar o limiar de poda não implica que a poda seja elegível.

    def test_identity_insertion_preserves_logits_and_child_learns(self):
        x = self.inputs()
        model = MLP(seed=321, depth=1, divisor=DELTA)
        before, _ = model.forward(x)
        child = Layer(np.eye(WIDTH), np.zeros(WIDTH), serial=1)
        model.hidden.append(child)
        after, _ = model.forward(x)
        np.testing.assert_allclose(after, before, rtol=0, atol=1e-13)
        old = child.w.copy()
        model.train(x, np.array([0, 1, 0, 1, 1, 0, 1]))
        self.assertGreater(np.linalg.norm(child.w - old), 0)
