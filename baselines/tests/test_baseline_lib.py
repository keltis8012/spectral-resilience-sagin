# -*- coding: utf-8 -*-
"""Unit tests for baseline_lib.py -- analytic profiles and closed-form checks.

Run from 02_experiments/baselines:
  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import baseline_lib as BL


class TestScaleIdentity(unittest.TestCase):
    def test_t5_identity_random_profiles(self):
        rng = np.random.default_rng(0)
        for n in (5, 8, 13, 25, 40):
            for _ in range(20):
                x = np.sort(rng.random(n - 1))[::-1]
                prof = np.concatenate(([1.0], x, [0.0]))
                eps = BL.eps_trapezoid(prof)
                R = BL.schneider_R_profile(prof)
                self.assertAlmostEqual(eps - R, 1.0 / (2 * n), places=13)

    def test_t5_on_complete_graph(self):
        for n in (5, 20, 40):
            G = nx.complete_graph(n)
            prof, order, g0, conn = BL.greedy_profile(G)
            self.assertAlmostEqual(BL.eps_trapezoid(prof), 0.5, places=13)
            self.assertAlmostEqual(BL.schneider_R_profile(prof),
                                   (n - 1) / (2.0 * n), places=13)
            self.assertAlmostEqual(BL.schneider_R_attack(G),
                                   (n - 1) / (2.0 * n), places=13)


class TestProfiles(unittest.TestCase):
    def test_star_profile(self):
        N = 40
        G = nx.star_graph(N - 1)
        prof, order, g0, conn = BL.greedy_profile(G)
        want = np.full(N + 1, 1.0 / N)
        want[0] = 1.0
        want[N] = 0.0
        np.testing.assert_allclose(prof, want, atol=1e-14)

    def test_path_profile_first_step(self):
        N = 40
        G = nx.path_graph(N)
        prof, order, g0, conn = BL.greedy_profile(G)
        self.assertAlmostEqual(prof[1], 20.0 / N, places=14)

    def test_profile_monotone(self):
        for G in (nx.cycle_graph(20), nx.path_graph(20), nx.complete_graph(12),
                  nx.gnp_random_graph(20, 0.3, seed=3)):
            prof, *_ = BL.greedy_profile(G)
            self.assertTrue(np.all(np.diff(prof) <= 1e-12))


class TestClassicMetrics(unittest.TestCase):
    def test_global_efficiency(self):
        self.assertAlmostEqual(BL.global_efficiency(nx.complete_graph(6)), 1.0, places=13)
        n = 5
        G = nx.path_graph(n)
        want = 0.0
        for i in range(n):
            for j in range(n):
                if i != j:
                    want += 1.0 / abs(i - j)
        self.assertAlmostEqual(BL.global_efficiency(G), want / (n * (n - 1)), places=13)

    def test_degree_entropy(self):
        self.assertAlmostEqual(BL.degree_entropy(nx.complete_graph(10)), 1.0, places=13)
        self.assertAlmostEqual(BL.degree_entropy(nx.cycle_graph(10)), 1.0, places=13)
        H = BL.degree_entropy(nx.star_graph(9))
        self.assertTrue(0.5 < H < 0.8)

    def test_vertex_integrity(self):
        self.assertAlmostEqual(
            BL.vertex_integrity_normalized(np.r_[1.0, np.full(39, 1.0 / 40), 0.0]),
            2.0 / 40, places=13)
        self.assertAlmostEqual(
            BL.vertex_integrity_normalized(np.linspace(1, 0, 21)), 1.0, places=13)
        q = np.linspace(0, 1, 4001)
        r1 = np.clip(1 - 2 * q, 0, None)
        r2 = 1 - np.sqrt(q)
        Ifun = lambda r: float(np.min(q + r))
        lhs, rhs = Ifun(0.5 * r1 + 0.5 * r2), 0.5 * Ifun(r1) + 0.5 * Ifun(r2)
        self.assertGreater(lhs - rhs, 0.02)
        self.assertAlmostEqual(lhs, 0.6464, places=3)

    def test_spectral(self):
        self.assertAlmostEqual(BL.algebraic_connectivity(nx.complete_graph(20)), 20.0, places=10)
        G = nx.complete_graph(5)
        G.add_node(99)
        self.assertAlmostEqual(BL.algebraic_connectivity(G), 0.0, places=13)
        K3 = nx.complete_graph(3)
        want = np.log((np.exp(2) + 2 * np.exp(-1)) / 3)
        self.assertAlmostEqual(BL.natural_connectivity(K3), want, places=12)
        self.assertAlmostEqual(BL.natural_connectivity(nx.empty_graph(5)), 0.0, places=13)


class TestPublishedMetrics(unittest.TestCase):
    def _graphs(self):
        return [nx.complete_graph(10), nx.star_graph(19), nx.cycle_graph(20),
                nx.path_graph(20), nx.gnp_random_graph(20, 0.35, seed=5),
                nx.barabasi_albert_graph(20, 3, seed=5)]

    def test_ranges(self):
        for G in self._graphs():
            prof, order, *_ = BL.greedy_profile(G)
            vals = dict(xiao=BL.xiao_proxy(G, prof=prof),
                        zhou=BL.zhou_proxy(G, order),
                        guo=BL.guo_proxy(G),
                        gao=BL.gao_structure_entropy(G))
            for name, v in vals.items():
                self.assertTrue(-1e-12 <= v <= 1.0 + 1e-12,
                                '%s=%r on N=%d' % (name, v, G.number_of_nodes()))

    def test_xiao_equals_profile_point(self):
        G = nx.cycle_graph(20)
        prof, *_ = BL.greedy_profile(G)
        self.assertAlmostEqual(BL.xiao_proxy(G, prof=prof), 19.0 / 20, places=14)

    def test_zhou_uniform_importance(self):
        G = nx.cycle_graph(12)
        prof, order, *_ = BL.greedy_profile(G)
        self.assertTrue(0.7 < BL.zhou_proxy(G, order) <= 1.0)

    def test_schneider_attack_differs_from_profile(self):
        # BA40: the adaptive-degree attack and the greedy worst-case profile are
        # genuinely different protocols (0.2375 vs 0.2513 on the pipeline's BA40)
        G = nx.barabasi_albert_graph(40, 3, seed=7)
        prof, *_ = BL.greedy_profile(G)
        self.assertGreater(abs(BL.schneider_R_profile(prof)
                               - BL.schneider_R_attack(G)), 1e-3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
