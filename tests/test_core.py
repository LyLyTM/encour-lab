import math
import unittest
from fractions import Fraction as F

from encour_lab.core import *


class TestPopulation(unittest.TestCase):
    def setUp(self):
        self.pop = uniform_population(10, "constant")
        self.menu = menu_uniform(self.pop)

    def test_theta_and_g(self):
        self.assertEqual(theta(self.pop), F(1, 5))
        self.assertEqual(g_of_p(self.pop, F(1, 2)), F(1, 10))
        self.assertEqual(g_of_p(self.pop, F(1)), theta(self.pop))
        self.assertEqual(g_of_p(self.pop, F(0)), F(0))

    def test_arm_mean_var(self):
        self.assertEqual(arm_mean(self.pop, F(0)), F(1, 2))
        self.assertEqual(arm_var(self.pop, F(0)), F(1, 4))
        m = arm_mean(self.pop, F(9, 10))
        self.assertEqual(arm_var(self.pop, F(9, 10)), m * (1 - m))

    def test_covered_mass(self):
        self.assertEqual(covered_mass(self.pop, F(3, 10)), F(3, 10))
        self.assertEqual(covered_mass(self.pop, F(1, 3)), F(3, 10))

    def test_profiles_theta(self):
        self.assertEqual(theta(uniform_population(10, "never_only")),
                         F(1, 20))
        self.assertEqual(theta(uniform_population(10, "zero")), F(0))
        dec = uniform_population(10, "decreasing")
        inc = uniform_population(10, "increasing")
        self.assertGreater(g_of_p(dec, F(1, 2)), g_of_p(inc, F(1, 2)))


class TestBias(unittest.TestCase):
    def setUp(self):
        self.pop = uniform_population(10, "constant")
        self.menu = menu_uniform(self.pop)

    def arm(self, p):
        return [a for a in self.menu if a.p == p][0]

    def test_single_arm_bias_is_uncovered_mass(self):
        for p in [F(1, 10), F(1, 2), F(9, 10)]:
            self.assertEqual(bias_bound(self.pop, [self.arm(p)], [F(1)]),
                             1 - p)

    def test_mandate_bias_zero(self):
        self.assertEqual(bias_bound(self.pop, [self.arm(F(1))], [F(1)]), 0)

    def test_no_experiment_bias(self):
        self.assertEqual(bias_bound(self.pop, [], []), F(1))
        self.assertEqual(bias_bound(self.pop, [self.arm(F(1, 2))], [F(0)]),
                         F(1))

    def test_shrinkage_bias_formula(self):
        # bias(alpha) = 1 - alpha*p for 0 <= alpha <= 1, single arm
        for alpha in [F(0), F(1, 4), F(1, 2), F(1)]:
            self.assertEqual(
                bias_bound(self.pop, [self.arm(F(1, 2))], [alpha]),
                1 - alpha / 2)

    def test_late_extrapolation_doubles_bias(self):
        # alpha = 1/p (scale complier effect to population): bias 2(1-p)
        self.assertEqual(bias_bound(self.pop, [self.arm(F(1, 2))], [F(2)]),
                         F(1))
        self.assertEqual(
            bias_bound(self.pop, [self.arm(F(4, 5))], [F(5, 4)]), F(2, 5))

    def test_negative_alpha_bias(self):
        arms = [self.arm(F(1, 10)), self.arm(F(1))]
        # A = 0 on first segment, 1 elsewhere: bias = first mass
        self.assertEqual(bias_bound(self.pop, arms, [F(-1), F(1)]), F(1, 10))

    def test_sign_restriction_same_width(self):
        arms = [self.arm(F(1, 2))]
        for alpha in [F(1, 2), F(1), F(2)]:
            lo, hi = bias_interval(self.pop, arms, [alpha], True)
            lo2, hi2 = bias_interval(self.pop, arms, [alpha], False)
            # sign restriction halves the guaranteed width
            self.assertEqual(hi - lo, bias_bound(self.pop, arms, [alpha]))
            self.assertEqual(hi2 - lo2,
                             2 * bias_bound(self.pop, arms, [alpha]))

    def test_tau_max_scales_bias(self):
        pop = uniform_population(10, "zero", tau_max=F(1, 5))
        self.assertEqual(bias_bound(pop, [], []), F(1, 5))


class TestVarianceAllocation(unittest.TestCase):
    def setUp(self):
        self.pop = uniform_population(10, "constant")
        self.menu = menu_uniform(self.pop)
        self.arm = [a for a in self.menu if a.p == F(9, 10)][0]

    def test_variance_formula(self):
        var = estimator_variance(self.pop, [self.arm], [F(1)], [100], 100)
        expect = arm_var(self.pop, F(9, 10)) / 100 + F(1, 400)
        self.assertEqual(var, expect)

    def test_optimal_allocation_matches_brute_force(self):
        # continuous optimum <= every integer allocation, and the closed
        # form equals Var at the closed-form counts
        budget = 200
        cont = optimal_allocation_var(self.pop, [self.arm], [1.0], budget)
        ns = optimal_allocation(self.pop, [self.arm], [1.0], budget)
        var_at = float(estimator_variance(
            self.pop, [self.arm], [F(1)],
            [F(ns[0]).limit_denominator(10 ** 9)],
            F(ns[1]).limit_denominator(10 ** 9)))
        self.assertAlmostEqual(cont, var_at, places=9)
        best_int = min(
            float(estimator_variance(self.pop, [self.arm], [F(1)], [n],
                                     int((budget - n * float(self.arm.cost)))))
            for n in range(1, 60)
            if budget - n * float(self.arm.cost) >= 1)
        self.assertLessEqual(cont, best_int + 1e-12)

    def test_integer_allocation_near_continuous(self):
        ns, var = integer_allocation(self.pop, [self.arm], [F(1)], 200)
        cont = optimal_allocation_var(self.pop, [self.arm], [1.0], 200)
        self.assertLess(var / cont, 1.01)
        self.assertLessEqual(ns[0] * float(self.arm.cost) + ns[1], 200)

    def test_allocation_spends_budget(self):
        ns = optimal_allocation(self.pop, [self.arm], [1.0], 1000)
        spent = ns[0] * float(self.arm.cost) + ns[1]
        self.assertAlmostEqual(spent, 1000, places=6)


class TestDesign(unittest.TestCase):
    def setUp(self):
        self.pop = uniform_population(10, "constant")
        self.menu = menu_uniform(self.pop)

    def test_oracle_beats_restricted(self):
        oracle = oracle_design(self.pop, self.menu, 200, max_arms=2)
        eq = [a for a in self.menu if a.p in (F(1, 5), F(1, 2), F(4, 5))]
        self.assertLessEqual(oracle["width"],
                             restricted_design(self.pop, eq, 200)["width"]
                             + 1e-9)
        self.assertLessEqual(oracle["width"],
                             direct_design(self.pop, self.menu, 200)["width"]
                             + 1e-9)

    def test_width_decreases_in_budget(self):
        widths = [single_arm_design(self.pop, self.menu, b)["width"]
                  for b in (50, 200, 1000, 5000)]
        self.assertEqual(widths, sorted(widths, reverse=True))

    def test_mandate_dropped_when_expensive(self):
        menu = menu_uniform(self.pop, mandate_cost=F(40))
        oracle = oracle_design(self.pop, menu, 1000, max_arms=2)
        self.assertNotIn(F(1), [a.p for a in oracle["arms"]
                                if abs(oracle["alphas"][
                                    oracle["arms"].index(a)]) > 0.01])

    def test_no_experiment_when_tau_max_small(self):
        pop = uniform_population(10, "zero", tau_max=F(1, 5))
        oracle = oracle_design(pop, self.menu, 100, max_arms=2)
        self.assertAlmostEqual(oracle["width"], 0.4, places=6)

    def test_negative_alpha_replaces_expensive_control(self):
        pop = uniform_population(10, "constant", mu0=F(1, 10))
        menu = menu_uniform(pop, a=F(10), gamma=1, mandate_cost=F(5))
        oracle = oracle_design(pop, menu, 30, max_arms=2,
                               control_cost=F(10))
        self.assertTrue(any(al < -0.9 for al in oracle["alphas"]))
        self.assertAlmostEqual(oracle["alloc"][-1], 0.0, places=4)

    def test_alpha_optimizer_matches_grid_single_arm(self):
        arm = [a for a in self.menu if a.p == F(1, 2)][0]
        alphas, hw = optimize_alpha(self.pop, [arm], 100)
        grid = min(design_objective(self.pop, [arm],
                                    [F(i, 100)], 100)
                   for i in range(-100, 201))
        self.assertLessEqual(hw, grid + 1e-6)


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.pop = uniform_population(10, "constant")
        self.menu = menu_uniform(self.pop)
        self.arm = [a for a in self.menu if a.p == F(9, 10)][0]

    def test_binomial_pmf_sums_to_one(self):
        self.assertEqual(sum(binomial_pmf(12, F(3, 7))), 1)

    def test_exact_coverage_worst_case(self):
        r = exact_coverage(self.pop, [self.arm], [F(1)], [20], 20)
        self.assertGreater(float(r["coverage"]), 0.95)
        self.assertGreaterEqual(float(r["worst_coverage"]), 0.94)
        self.assertLessEqual(float(r["worst_coverage"]),
                             float(r["coverage"]) + 1e-12)

    def test_coverage_curve_interior_overcovers(self):
        curve = dict(coverage_curve(self.pop, [self.arm], [F(1)],
                                    [20], 20, [-0.1, 0.0, 0.1]))
        self.assertGreater(curve[0.0], curve[0.1])
        self.assertGreater(curve[0.0], 0.98)

    def test_mandate_coverage_near_nominal(self):
        arm = [a for a in self.menu if a.p == F(1)][0]
        r = exact_coverage(self.pop, [arm], [F(1)], [30], 30)
        self.assertEqual(r["bias"], 0.0)
        self.assertGreater(float(r["coverage"]), 0.93)
        self.assertLess(float(r["coverage"]), 0.995)


class TestMenus(unittest.TestCase):
    def test_menu_uniform_costs_increase(self):
        pop = uniform_population(10, "constant")
        menu = menu_uniform(pop)
        costs = [a.cost for a in menu[:-1]]
        self.assertEqual(costs, sorted(costs))
        self.assertEqual(menu[-1].p, 1)

    def test_per_taker_cheaper(self):
        pop = uniform_population(10, "constant")
        a = menu_uniform(pop)
        b = menu_uniform(pop, per_taker=True)
        self.assertTrue(all(x.cost >= y.cost for x, y in zip(a, b)))

    def test_ghana_menu(self):
        menu = menu_ghana()
        self.assertEqual(menu[-1].p, 1)
        self.assertTrue(all(a.cost > 1 for a in menu))


if __name__ == "__main__":
    unittest.main()
