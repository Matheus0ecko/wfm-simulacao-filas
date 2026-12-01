import math
import unittest

import numpy as np

from simulacao import erlang_c_sl, estimate_patience, simulate, simulate_mean


class SimulationTest(unittest.TestCase):
    def test_matches_erlang_c_when_assumptions_hold(self):
        # chegadas Poisson + atendimento exponencial + sem abandono: simulação ~ fórmula
        sim = simulate(240, 19, aht_s=240, hours=400, seed=1)
        self.assertAlmostEqual(sim["sl"], erlang_c_sl(16, 19, 240), delta=0.02)

    def test_resampled_service_times(self):
        fixed = np.full(1000, 240.0)  # atendimento determinístico: fila menor que a exponencial
        det = simulate(240, 18, service_times=fixed, hours=200, seed=2)["sl"]
        exp = simulate(240, 18, aht_s=240, hours=200, seed=2)["sl"]
        self.assertGreater(det, exp)

    def test_abandonment_counted(self):
        sim = simulate(240, 16, aht_s=240, patience_s=30, hours=50, seed=3)
        self.assertGreater(sim["abandono"], 0)

    def test_requires_service_model(self):
        with self.assertRaises(ValueError):
            simulate(10, 2)

    def test_patience_mle(self):
        waits = np.array([10.0, 20.0, 30.0, 40.0])
        answered = np.array([True, True, False, True])
        self.assertEqual(estimate_patience(waits, answered), 100.0)
        self.assertTrue(math.isinf(estimate_patience(waits, np.ones(4, bool))))

    def test_simulate_mean(self):
        r = simulate_mean(reps=2, calls_per_hour=100, agents=10, aht_s=120)
        self.assertTrue(0 <= r["sl"] <= 1)


if __name__ == "__main__":
    unittest.main()
