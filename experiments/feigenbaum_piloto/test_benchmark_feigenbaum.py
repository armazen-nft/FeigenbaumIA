import unittest

import numpy as np

from benchmark_feigenbaum import ARMS, BATCH, DELTA, MLP, PARAM_CAP, dataset, run_arm


class BenchmarkTest(unittest.TestCase):
    def test_growing_arms_differ_only_in_inheritance_at_first_growth(self):
        a, b = MLP(101, 1, DELTA), MLP(101, 1, 2)
        for ma, mb in zip(a.layers(), b.layers()):
            np.testing.assert_array_equal(ma.w, mb.w)
            np.testing.assert_array_equal(ma.b, mb.b)
        for m, divisor in ((a, DELTA), (b, 2)):
            p = m.hidden[0]
            p.entropy = 1.0
            m.policy_step(8, 1_000_000)
            c = m.hidden[1]
            np.testing.assert_array_equal(c.w, p.w / divisor)
            np.testing.assert_array_equal(c.b, p.b / divisor)
            self.assertFalse(np.shares_memory(c.w, p.w))
            self.assertEqual(c.step, 0)

    def test_child_receives_a_gradient_and_updates_after_growth(self):
        model = MLP(101, 1, DELTA)
        x, y, _, _ = dataset(101, "linear")
        train_slice = slice(0, BATCH)
        for _ in range(8):
            model.train(x[train_slice], y[train_slice])
        model.policy_step(8, 1_000_000)
        c = model.hidden[1]
        prior = c.w.copy()
        model.train(x[train_slice], y[train_slice])
        self.assertGreater(float(np.linalg.norm(prior - c.w)), 0.0)
        event = model.events[0]
        self.assertGreater(event["gradiente_l2_primeiro_lote"], 0.0)
        self.assertEqual(event["primeira_atualizacao_passo_local"], 1)

    def test_eval_does_not_change_topology_monitor(self):
        m = MLP(101, 1, DELTA)
        x, y, xt, _ = dataset(101, "xor")
        m.train(x[:BATCH], y[:BATCH])
        state = tuple((l.serial, l.step, l.alive, l.entropy) for l in m.layers())
        m.forward(xt)
        self.assertEqual(state, tuple((l.serial, l.step, l.alive, l.entropy) for l in m.layers()))

    def test_no_growth_when_child_cannot_train_in_remaining_budget(self):
        m = MLP(101, 1, DELTA)
        m.hidden[0].entropy = 1.0
        m.policy_step(8, m.mac_units())
        self.assertEqual(m.events, [])

    def test_registered_budget_even_after_pruning(self):
        m = MLP(101, 1, DELTA)
        for i in range(8):
            for l in m.hidden:
                l.entropy = 1.0
            m.policy_step(i * 8, 1_000_000)
        self.assertEqual(m.total_params(), PARAM_CAP)
        for i in range(8):
            for l in m.hidden:
                l.entropy = 0.0 if l.serial != 0 else 1.0
            m.policy_step(i * 8, 1_000_000)
        self.assertEqual(len(m.hidden), 4)
        self.assertEqual(sum(l.alive for l in m.hidden), 1)
        self.assertEqual(m.total_params(), PARAM_CAP)

    def test_both_caps_and_reproducibility_of_paired_run(self):
        budget = 2_000_000
        self.assertEqual(len(ARMS), 6)
        for arm in ARMS:
            a = run_arm(101, "xor", arm, budget)
            b = run_arm(101, "xor", arm, budget)
            del a["segundos_treino"], b["segundos_treino"]
            self.assertEqual(a, b)
            self.assertLessEqual(a["macs_proxy_treino"], budget)
            self.assertLessEqual(a["parametros_registrados"], PARAM_CAP)
            self.assertGreater(a["passos"], 0)


if __name__ == "__main__":
    unittest.main()
