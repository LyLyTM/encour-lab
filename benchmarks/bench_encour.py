"""Benchmark tables for encour-lab (encouragement design under partial
identification, arXiv:2612.27973 abstract-level analogue)."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import time
from fractions import Fraction as F

from encour_lab.core import *


def fmt(x, d=4):
    return f"{x:.{d}f}"


def arms_str(design):
    parts = [f"{a.name}:{al:+.2f}" for a, al in
             zip(design["arms"], design["alphas"]) if abs(al) > 0.01]
    return ",".join(parts) if parts else "(none)"


def main():
    t0 = time.time()
    pop = uniform_population(10, "constant")
    menu = menu_uniform(pop)

    print("== 1. Baseline menu (cost 1+2p^2, mandate 20) ==")
    for a in menu:
        print(f"  {a.name:8s} p={float(a.p):.1f} cost={float(a.cost):6.2f} "
              f"G(p)={float(g_of_p(pop, a.p)):.3f} "
              f"bias(alpha=1)={float(bias_bound(pop, [a], [F(1)])):.2f}")

    print("== 2. Oracle vs naive designs by budget ==")
    eq = [a for a in menu if a.p in (F(1, 5), F(1, 2), F(4, 5))]
    for b in (50, 200, 1000, 5000, 20000):
        o = oracle_design(pop, menu, b)
        d = direct_design(pop, menu, b)
        r = restricted_design(pop, eq, b)
        e = equal_spaced_design(pop, menu, b)
        print(f"  B={b:6d} oracle {arms_str(o):18s} w={fmt(o['width'])} "
              f"direct w={fmt(d['width'])} eqsp-opt w={fmt(r['width'])} "
              f"eqsp-naive w={fmt(e['width'])}")

    print("== 3. Mandate cost sweep (B=1000): when is universal dropped? ==")
    for mc in (3, 5, 8, 12, 20, 30, 40, 80):
        m = menu_uniform(pop, mandate_cost=F(mc))
        o = oracle_design(pop, m, 1000, max_arms=2)
        print(f"  mandate_cost={mc:3d} oracle {arms_str(o):18s} "
              f"w={fmt(o['width'])}")

    print("== 4. No universal arm: width -> identification floor 0.2 ==")
    menu2 = [a for a in menu if a.p < 1]
    for b in (200, 1000, 5000, 20000, 100000):
        o = oracle_design(pop, menu2, b, max_arms=2)
        excess = o["width"] - 0.2
        print(f"  B={b:6d} {arms_str(o):18s} w={fmt(o['width'])} "
              f"excess={fmt(excess)} excess*sqrt(B)={excess * b ** 0.5:.2f}")

    print("== 5. Tiny budget / small tau_max: no experiment can win ==")
    for b in (5, 10, 20, 50):
        s = single_arm_design(pop, menu, b)
        print(f"  B={b:3d} single {s['arms'][0].name} "
              f"alpha={s['alphas'][0]:.3f} w={fmt(s['width'])} "
              f"(no-experiment w=2.0000)")
    for tm in (F(1), F(1, 2), F(1, 5)):
        p2 = uniform_population(10, "zero", tau_max=tm)
        o = oracle_design(p2, menu, 100, max_arms=2)
        print(f"  tau_max={float(tm):.1f} B=100 oracle {arms_str(o):18s} "
              f"w={fmt(o['width'])} (no-experiment w={2 * float(tm):.4f})")

    print("== 6. Expensive control: negative alpha replaces control ==")
    pop2 = uniform_population(10, "constant", mu0=F(1, 10))
    menu3 = menu_uniform(pop2, a=F(10), gamma=1, mandate_cost=F(5))
    for cc in (F(1), F(3), F(10), F(30), F(100)):
        o = oracle_design(pop2, menu3, 30, max_arms=2, control_cost=cc)
        print(f"  control_cost={float(cc):6.1f} {arms_str(o):24s} "
              f"w={fmt(o['width'])} alloc={[round(x, 1) for x in o['alloc']]}")

    print("== 7. Random menus: how often does multi-arm beat single? ==")
    rng = random.Random(1)
    gains = []
    for _ in range(24):
        mu0 = F(rng.choice([1, 2, 3, 5]), 10)
        prof = rng.choice(["constant", "decreasing", "increasing"])
        p3 = uniform_population(10, prof, mu0=mu0)
        m = menu_uniform(p3, a=F(rng.choice([1, 3, 10, 30, 100])),
                         gamma=rng.choice([1, 2, 3, 4, 6]),
                         mandate_cost=F(rng.choice([5, 20, 100, 500])))
        b = rng.choice([30, 100, 300, 1000, 3000])
        cc = F(rng.choice([1, 1, 3, 10]))
        o = oracle_design(p3, m, b, max_arms=2, control_cost=cc)
        s = single_arm_design(p3, m, b, control_cost=cc)
        gains.append((s["width"] - o["width"]) / s["width"])
    gains.sort()
    print(f"  24 menus: median gain {gains[12]:.4f}, "
          f"max {gains[-1]:.4f}, gain>0.1% in "
          f"{sum(1 for g in gains if g > 0.001)}/24")

    print("== 8. Exact coverage, arm p=0.9 alpha=1 (bias bound 0.1) ==")
    arm = [a for a in menu if a.p == F(9, 10)][0]
    for n in (10, 20, 30):
        for mode in ("oracle", "plugin"):
            r = exact_coverage(pop, [arm], [F(1)], [n], n, se_mode=mode)
            print(f"  n={n:2d} {mode:6s} coverage={float(r['coverage']):.4f} "
                  f"worst-u={float(r['worst_coverage']):.4f} "
                  f"at u={r['worst_u']:+.3f}")

    print("== 9. Coverage vs unidentified shift u (n=20, oracle se) ==")
    us = [round(-0.1 + 0.025 * i, 3) for i in range(9)]
    for u, c in coverage_curve(pop, [arm], [F(1)], [20], 20, us):
        print(f"  u={u:+.3f} coverage={c:.4f}")

    print("== 10. Tau profile: width robust, actual bias is not ==")
    for prof in ("constant", "decreasing", "increasing", "never_only",
                 "zero"):
        p4 = uniform_population(10, prof)
        o = oracle_design(p4, menu, 200, max_arms=2)
        r = exact_coverage(p4, [arm], [F(1)], [20], 20)
        print(f"  {prof:11s} theta={float(theta(p4)):+.3f} "
              f"theta-G(.9)={float(theta(p4) - g_of_p(p4, F(9, 10))):+.3f} "
              f"oracle w={fmt(o['width'])} coverage(n=20)="
              f"{float(r['coverage']):.4f}")

    print("== 11. Cost convexity: optimal single arm (B=1000) ==")
    for gamma in (1, 2, 3, 4, 6):
        for a in (1, 10, 50):
            m = menu_uniform(pop, a=F(a), gamma=gamma,
                             mandate_cost=F(200))
            s = single_arm_design(pop, m, 1000)
            print(f"  gamma={gamma} a={a:2d} arm={s['arms'][0].name:8s} "
                  f"alpha={s['alphas'][0]:.3f} w={fmt(s['width'])}")

    print("== 12. Incentive paid per participant vs per taker ==")
    for per_taker in (False, True):
        m = menu_uniform(pop, a=F(10), gamma=2, mandate_cost=F(200),
                         per_taker=per_taker)
        for b in (200, 1000):
            s = single_arm_design(pop, m, b)
            print(f"  per_taker={per_taker} B={b} arm={s['arms'][0].name} "
                  f"w={fmt(s['width'])}")

    print("== 13. Ghana-style analogue (universal cost 40) ==")
    g = menu_ghana()
    for b in (200, 1000, 5000):
        o = oracle_design(pop, g, b, max_arms=2)
        d = direct_design(pop, g, b)
        e = equal_spaced_design(pop, g, b)
        print(f"  B={b:5d} oracle {arms_str(o):18s} w={fmt(o['width'])} "
              f"direct w={fmt(d['width'])} eqsp-naive w={fmt(e['width'])} "
              f"oracle/eqsp={o['width'] / e['width']:.3f}")

    print("== 14. Integer vs continuous allocation ==")
    for b in (50, 200, 1000):
        ns, var = integer_allocation(pop, [arm], [F(1)], b)
        cont = optimal_allocation_var(pop, [arm], [1.0], b)
        print(f"  B={b:5d} integer ns={ns} var ratio={var / cont:.5f}")

    print("== 15. LATE extrapolation alpha=1/p vs alpha=1 (B=1000) ==")
    for p in (F(1, 5), F(1, 2), F(4, 5)):
        a_arm = [a for a in menu if a.p == p][0]
        w1 = 2 * design_objective(pop, [a_arm], [F(1)], 1000)
        w2 = 2 * design_objective(pop, [a_arm], [1 / p], 1000)
        lo, hi = bias_interval(pop, [a_arm], [1 / p], True)
        print(f"  p={float(p):.1f} w(alpha=1)={fmt(w1)} "
              f"w(alpha=1/p)={fmt(w2)} sign-restricted bias interval "
              f"[{float(lo):+.2f},{float(hi):+.2f}]")

    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
