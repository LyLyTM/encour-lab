"""Exact-rational laboratory for encouragement-experiment design under
partial identification (arXiv:2612.27973, abstract-level analogue).

Model (finite, exact).  The population is split into threshold segments
ordered by the incentive needed to take treatment: segment ``j`` has mass
``w_j`` (Fraction) and treatment effect ``tau_j`` with ``|tau_j| <= tau_max``.
An incentive arm with take-up rate ``p`` treats exactly the segments whose
cumulative mass is ``<= p``; the last segment(s) may be never-takers whom no
incentive moves.  The policy of interest is universal treatment, so the
estimand is ``theta = sum_j w_j tau_j``.  An arm observes the binary-outcome
mean ``m(p) = mu0 + G(p)`` with ``G(p) = sum_{covered j} w_j tau_j``; the
part of theta living in uncovered segments is only partially identified.

Estimator class: ``theta_hat = sum_a alpha_a (mhat_a - mhat_0)`` over chosen
arms plus a control arm.  Writing ``A_j = sum_{a covers j} alpha_a``, the
worst-case identification bias over ``|tau_j| <= tau_max`` is exactly
``tau_max * sum_j w_j |1 - A_j|`` (Fraction).  The guaranteed (worst-case)
confidence interval half-width is ``bias + z * sqrt(Var)``; bias and
variance are exact Fractions, only the square root is float.

Design = choice of arms, estimator weights alpha, and participant counts
under a budget.  For a fixed arm set the objective is convex in alpha
(piecewise-linear bias + norm-like sampling term under the optimal
continuous allocation), so coordinate-wise ternary search finds the optimum;
arm subsets are enumerated.  Exact small-sample coverage enumerates every
binomial count vector with Fraction probabilities, including the worst case
over the unidentified part of theta.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "Arm", "Population", "make_population", "uniform_population",
    "covered_mass", "g_of_p", "theta", "arm_mean", "arm_var",
    "bias_bound", "estimator_variance", "half_width", "width",
    "optimal_allocation_var", "optimal_allocation",
    "optimize_alpha", "design_objective", "oracle_design",
    "single_arm_design", "direct_design", "equal_spaced_design",
    "equal_allocation_design", "binomial_pmf", "exact_coverage",
    "coverage_curve", "menu_uniform", "menu_ghana", "integer_allocation",
    "restricted_design", "bias_interval",
]

F = Fraction


@dataclass(frozen=True)
class Arm:
    name: str
    p: F          # take-up rate in [0, 1]
    cost: F       # cost per participant


@dataclass(frozen=True)
class Population:
    masses: tuple   # tuple[Fraction], threshold order, sums to 1
    taus: tuple     # tuple[Fraction], |tau| <= tau_max
    mu0: F          # control outcome mean
    tau_max: F = F(1)

    @property
    def cum(self):
        out, s = [], F(0)
        for w in self.masses:
            s += w
            out.append(s)
        return tuple(out)


def make_population(masses, taus, mu0=F(1, 2), tau_max=F(1)):
    masses = tuple(F(w) for w in masses)
    taus = tuple(F(t) for t in taus)
    assert len(masses) == len(taus) and masses
    assert sum(masses) == 1 and all(w > 0 for w in masses)
    assert all(abs(t) <= tau_max for t in taus)
    pop = Population(masses, taus, F(mu0), F(tau_max))
    for p in [F(0)] + list(pop.cum):
        m = arm_mean(pop, p)
        assert 0 <= m <= 1, f"outcome mean out of [0,1] at p={p}: {m}"
    return pop


def uniform_population(n_seg=10, tau_profile="constant", mu0=F(1, 2),
                       tau_max=F(1)):
    """Equal-mass threshold segments; tau profile over threshold order."""
    masses = [F(1, n_seg)] * n_seg
    if tau_profile == "constant":
        taus = [F(1, 5)] * n_seg
    elif tau_profile == "decreasing":      # eager takers benefit most
        taus = [F(n_seg - j, 2 * n_seg) for j in range(n_seg)]
    elif tau_profile == "increasing":      # reluctant takers benefit most
        taus = [F(j + 1, 2 * n_seg) for j in range(n_seg)]
    elif tau_profile == "never_only":      # all effect in last segment
        taus = [F(0)] * (n_seg - 1) + [F(1, 2)]
    elif tau_profile == "zero":
        taus = [F(0)] * n_seg
    else:
        raise ValueError(tau_profile)
    return make_population(masses, taus, mu0, tau_max)


def covered_mass(pop, p):
    return sum(w for w, c in zip(pop.masses, pop.cum) if c <= p)


def g_of_p(pop, p):
    """Identified part G(p) = sum of w_j tau_j over segments covered by p."""
    return sum(w * t for w, t, c in zip(pop.masses, pop.taus, pop.cum)
               if c <= p)


def theta(pop):
    return sum(w * t for w, t in zip(pop.masses, pop.taus))


def arm_mean(pop, p):
    return pop.mu0 + g_of_p(pop, p)


def arm_var(pop, p):
    m = arm_mean(pop, p)
    return m * (1 - m)


def bias_bound(pop, arms, alphas):
    """Exact worst-case |theta - E theta_hat| over |tau_j| <= tau_max."""
    total = F(0)
    for w, c in zip(pop.masses, pop.cum):
        a_j = sum(al for arm, al in zip(arms, alphas) if arm.p >= c)
        total += w * abs(1 - a_j)
    return pop.tau_max * total


def estimator_variance(pop, arms, alphas, ns, n0):
    """Exact Var(theta_hat) for given participant counts."""
    var = sum((al * al) * arm_var(pop, arm.p) / n
              for arm, al, n in zip(arms, alphas, ns))
    var += (sum(alphas) ** 2) * arm_var(pop, F(0)) / n0
    return var


def half_width(pop, arms, alphas, ns, n0, z=1.96):
    return float(bias_bound(pop, arms, alphas)) + z * math.sqrt(
        float(estimator_variance(pop, arms, alphas, ns, n0)))


def width(pop, arms, alphas, ns, n0, z=1.96):
    return 2.0 * half_width(pop, arms, alphas, ns, n0, z)


def _coeffs(pop, arms, alphas, control_cost=F(1)):
    """(beta_i, var_i, cost_i) rows incl. control, for allocation."""
    rows = [(float(al), float(arm_var(pop, arm.p)), float(arm.cost))
            for arm, al in zip(arms, alphas)]
    rows.append((float(sum(alphas)), float(arm_var(pop, F(0))),
                 float(control_cost)))
    return rows


def optimal_allocation_var(pop, arms, alphas, budget, control_cost=F(1)):
    """Min Var over continuous counts with sum cost_i n_i = budget.

    Closed form: n_i proportional to |beta_i| sqrt(var_i / cost_i), and
    min Var = (sum_i |beta_i| sqrt(var_i cost_i))^2 / budget.
    """
    s = sum(abs(b) * math.sqrt(v * c)
            for b, v, c in _coeffs(pop, arms, alphas, control_cost))
    return s * s / float(budget)


def optimal_allocation(pop, arms, alphas, budget, control_cost=F(1)):
    rows = _coeffs(pop, arms, alphas, control_cost)
    s = sum(abs(b) * math.sqrt(v * c) for b, v, c in rows)
    if s == 0:
        return [0.0] * len(rows)
    return [float(budget) * abs(b) * math.sqrt(v / c) / s
            for b, v, c in rows]


def design_objective(pop, arms, alphas, budget, z=1.96, control_cost=F(1)):
    """Worst-case half-width under optimal continuous allocation."""
    return float(bias_bound(pop, arms, alphas)) + z * math.sqrt(
        optimal_allocation_var(pop, arms, alphas, budget, control_cost))


def optimize_alpha(pop, arms, budget, z=1.96, control_cost=F(1),
                   lo=-1.0, hi=2.0, rounds=10):
    """Convex objective in alpha; coordinate ternary search.

    Alphas are floats here (bias_bound converts via Fraction(al) exactly
    for the dyadic values ternary search produces only approximately --
    so bias is evaluated in float through the same formula)."""
    k = len(arms)
    if k == 0:
        return [], float(pop.tau_max)

    seg = [(float(w), c) for w, c in zip(pop.masses, pop.cum)]
    cover = [[arm.p >= c for _, c in seg] for arm in arms]
    avars = [float(arm_var(pop, arm.p)) for arm in arms]
    acosts = [float(arm.cost) for arm in arms]
    v0, c0 = float(arm_var(pop, F(0))), float(control_cost)
    tm, sqB = float(pop.tau_max), math.sqrt(float(budget))

    def obj(alphas):
        b = 0.0
        for j, (w, _) in enumerate(seg):
            a_j = sum(al for al, cov in zip(alphas, cover) if cov[j])
            b += w * abs(1.0 - a_j)
        s = sum(abs(al) * math.sqrt(v * c)
                for al, v, c in zip(alphas, avars, acosts))
        s += abs(sum(alphas)) * math.sqrt(v0 * c0)
        return tm * b + z * s / sqB

    starts = [[0.0] * k, [1.0 / k] * k]
    for i in range(k):
        e = [0.0] * k
        e[i] = 1.0
        starts.append(e)
    best_alphas, best_obj = None, None
    for start in starts:
        alphas = list(start)
        alphas, val = _coord_descent(obj, alphas, lo, hi, rounds)
        if best_obj is None or val < best_obj:
            best_alphas, best_obj = alphas, val
    return best_alphas, best_obj


def _coord_descent(obj, alphas, lo, hi, rounds):
    k = len(alphas)
    for _ in range(rounds):
        improved = False
        for i in range(k):
            a, b = lo, hi
            for _ in range(35):
                m1 = a + (b - a) / 3
                m2 = b - (b - a) / 3
                t1 = alphas[:i] + [m1] + alphas[i + 1:]
                t2 = alphas[:i] + [m2] + alphas[i + 1:]
                if obj(t1) < obj(t2):
                    b = m2
                else:
                    a = m1
            new = (a + b) / 2
            if abs(new - alphas[i]) > 1e-10:
                improved = True
            alphas[i] = new
        if not improved:
            break
    return alphas, obj(alphas)


def oracle_design(pop, menu, budget, z=1.96, max_arms=3, control_cost=F(1)):
    """Enumerate arm subsets up to max_arms; optimize alpha + allocation."""
    best = None
    for r in range(0, min(max_arms, len(menu)) + 1):
        for arms in itertools.combinations(menu, r):
            alphas, hw = optimize_alpha(pop, list(arms), budget, z,
                                        control_cost)
            if best is None or hw < best["half_width"] - 1e-12:
                best = {"arms": list(arms), "alphas": alphas,
                        "half_width": hw, "width": 2 * hw,
                        "bias": float(bias_bound(
                            pop, list(arms),
                            [F(a).limit_denominator(10 ** 6) for a in alphas])),
                        "alloc": optimal_allocation(pop, list(arms), alphas,
                                                    budget, control_cost)}
    return best


def single_arm_design(pop, menu, budget, z=1.96, control_cost=F(1)):
    """Best one incentive arm (+control), alpha optimized (shrinkage)."""
    best = None
    for arm in menu:
        alphas, hw = optimize_alpha(pop, [arm], budget, z, control_cost)
        if best is None or hw < best["half_width"]:
            best = {"arms": [arm], "alphas": alphas, "half_width": hw,
                    "width": 2 * hw}
    return best


def direct_design(pop, menu, budget, z=1.96, control_cost=F(1)):
    """Compare the two policies directly: universal arm + control, alpha=1."""
    uni = [a for a in menu if a.p == 1]
    if not uni:
        return None
    arm = min(uni, key=lambda a: a.cost)
    hw = design_objective(pop, [arm], [F(1)], budget, z, control_cost)
    return {"arms": [arm], "alphas": [1.0], "half_width": hw, "width": 2 * hw}


def equal_spaced_design(pop, menu, budget, z=1.96, k=3, control_cost=F(1)):
    """Naive benchmark: k arms at equally spaced take-up, alpha split so the
    top arm carries the increment (alpha = e_top), equal budget shares."""
    targets = [F(i + 1, k + 1) for i in range(k)]
    arms = []
    for t in targets:
        arm = min(menu, key=lambda a: (abs(a.p - t), a.cost))
        if arm not in arms:
            arms.append(arm)
    alphas = [F(0)] * len(arms)
    alphas[-1] = F(1)
    # equal budget share per arm incl. control
    share = F(budget) / (len(arms) + 1)
    ns = [share / a.cost for a in arms]
    n0 = share / control_cost
    hw = half_width(pop, arms, alphas, ns, n0, z)
    return {"arms": arms, "alphas": [float(a) for a in alphas],
            "half_width": hw, "width": 2 * hw}


def equal_allocation_design(pop, arms, budget, z=1.96, control_cost=F(1)):
    """Given arms, alpha=1 on top arm only, equal budget shares."""
    alphas = [F(0)] * len(arms)
    alphas[-1] = F(1)
    share = F(budget) / (len(arms) + 1)
    ns = [share / a.cost for a in arms]
    hw = half_width(pop, arms, alphas, ns, share / control_cost, z)
    return {"arms": list(arms), "half_width": hw, "width": 2 * hw}


def integer_allocation(pop, arms, alphas, budget, control_cost=F(1)):
    """Greedy integer counts (arms + control last) under integer budget;
    starts at 1 each, adds the participant with best variance drop/cost."""
    rows = _coeffs(pop, arms, alphas, control_cost)
    costs = [c for _, _, c in rows]
    ns = [1] * len(rows)
    spent = sum(costs)
    if spent > budget:
        return ns, float("inf")
    while True:
        best_gain, best_i = 0.0, None
        for i, (b, v, c) in enumerate(rows):
            if spent + c > budget or b == 0:
                continue
            gain = (b * b * v / ns[i] - b * b * v / (ns[i] + 1)) / c
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_i is None:
            break
        ns[best_i] += 1
        spent += costs[best_i]
    var = sum(b * b * v / n for (b, v, _), n in zip(rows, ns))
    return ns, var


def binomial_pmf(n, p):
    """Exact pmf list for Bin(n, p), p a Fraction."""
    return [F(math.comb(n, k)) * p ** k * (1 - p) ** (n - k)
            for k in range(n + 1)]


def _coverage_outcomes(pop, arms, alphas, ns, n0, z, se_mode):
    """Enumerate count vectors; yield (prob, est, half_width) exact-ish.

    est and bias are Fractions; se is float (oracle: true variances;
    plugin: estimated from counts).  half = bias + z*se."""
    bias = bias_bound(pop, arms, alphas)
    means = [arm_mean(pop, a.p) for a in arms] + [arm_mean(pop, F(0))]
    counts = list(ns) + [n0]
    pmfs = [binomial_pmf(n, m) for n, m in zip(counts, means)]
    for ks in itertools.product(*[range(n + 1) for n in counts]):
        prob = F(1)
        for pmf, k in zip(pmfs, ks):
            prob *= pmf[k]
        if prob == 0:
            continue
        mhats = [F(k, n) for k, n in zip(ks, counts)]
        est = sum(al * (mh - mhats[-1])
                  for al, mh in zip(alphas, mhats))
        if se_mode == "oracle":
            var = estimator_variance(pop, arms, alphas, ns, n0)
            se = math.sqrt(float(var))
        elif se_mode == "plugin":
            vhat = [mh * (1 - mh) for mh in mhats]
            var = sum(al * al * vh / n
                      for al, vh, n in zip(alphas, vhat, ns))
            var += (sum(alphas) ** 2) * vhat[-1] / n0
            se = math.sqrt(float(var))
        else:
            raise ValueError(se_mode)
        yield prob, est, float(bias) + z * se


def exact_coverage(pop, arms, alphas, ns, n0, z=1.96, se_mode="oracle"):
    """Exact coverage of the guaranteed CI at the true theta, and the
    worst case over the unidentified shift u in [-bias, bias] (theta can
    move that far without changing any arm's sampling distribution when
    only uncovered-segment taus move; here bias_bound with alpha<=1 on
    covered segments -- the shift range used is the full bias bound, a
    conservative superset)."""
    th = float(theta(pop))
    bias = float(bias_bound(pop, arms, alphas))
    outcomes = list(_coverage_outcomes(pop, arms, alphas, ns, n0, z, se_mode))
    cov = sum(prob for prob, est, half in outcomes
              if abs(float(est) - th) <= half + 1e-12)
    # worst u: coverage(u) changes only at u = est-half-th, est+half-th
    cands = {-bias, bias, 0.0}
    for _, est, half in outcomes:
        for u in (float(est) - half - th, float(est) + half - th):
            if -bias <= u <= bias:
                cands.add(u)
    worst, worst_u = None, None
    for u in sorted(cands):
        c = sum(prob for prob, est, half in outcomes
                if abs(float(est) - th - u) <= half + 1e-12)
        if worst is None or c < worst:
            worst, worst_u = c, u
    return {"coverage": cov, "worst_coverage": worst, "worst_u": worst_u,
            "bias": bias}


def coverage_curve(pop, arms, alphas, ns, n0, us, z=1.96, se_mode="oracle"):
    th = float(theta(pop))
    outcomes = list(_coverage_outcomes(pop, arms, alphas, ns, n0, z, se_mode))
    return [(u, float(sum(prob for prob, est, half in outcomes
                           if abs(float(est) - th - u) <= half + 1e-12)))
            for u in us]


def menu_uniform(pop, a=F(2), gamma=2, mandate_cost=F(20), step=F(1, 10),
                 per_taker=False):
    """Arms at take-up grid; cost 1 + a p^gamma per participant (or the
    incentive part paid only to takers: 1 + a p^(gamma+1)... per_taker
    uses 1 + a*p*p^gamma), plus a universal/mandate arm p=1."""
    arms = []
    p = step
    while p < 1:
        if covered_mass(pop, p) == p:   # arm exactly on segment boundary
            c = 1 + a * p ** (gamma + 1) if per_taker else 1 + a * p ** gamma
            arms.append(Arm(f"p={float(p):.1f}", p, F(c)))
        p += step
    arms.append(Arm("mandate", F(1), F(mandate_cost)))
    return arms


def menu_ghana():
    """Stylized water-filter analogue (NOT the paper's calibration):
    price arms with concave take-up and subsidy cost per participant,
    plus an expensive universal-provision arm."""
    # (take-up, cost per participant): subsidy paid to takers + base 1
    spec = [(F(1, 10), F(21, 20)), (F(1, 5), F(11, 10)),
            (F(3, 10), F(6, 5)), (F(2, 5), F(13, 10)),
            (F(1, 2), F(3, 2)), (F(3, 5), F(7, 4)),
            (F(7, 10), F(9, 4)), (F(4, 5), F(3)),
            (F(9, 10), F(9, 2))]
    arms = [Arm(f"p={float(p):.1f}", p, c) for p, c in spec]
    arms.append(Arm("universal", F(1), F(40)))
    return arms


def restricted_design(pop, arms, budget, z=1.96, control_cost=F(1)):
    """Optimal alpha + allocation restricted to a given arm subset
    (fair version of a naive arm choice: only the arm set is naive)."""
    alphas, hw = optimize_alpha(pop, list(arms), budget, z, control_cost)
    return {"arms": list(arms), "alphas": alphas, "half_width": hw,
            "width": 2 * hw}


def bias_interval(pop, arms, alphas, sign_restricted=False):
    """Exact range of theta - E[theta_hat] over tau in the box.

    Default tau_j in [-tau_max, tau_max]: symmetric [-bias, bias].
    With sign restriction tau_j in [0, tau_max] the interval width is
    sum_j w_j |1 - A_j| * tau_max -- exactly half the symmetric width,
    because the centre can shift by the interval midpoint."""
    lo = hi = F(0)
    for w, c in zip(pop.masses, pop.cum):
        a_j = sum(al for arm, al in zip(arms, alphas) if arm.p >= c)
        d = w * (1 - a_j)
        if sign_restricted:
            lo += min(F(0), d * pop.tau_max)
            hi += max(F(0), d * pop.tau_max)
        else:
            lo -= abs(d) * pop.tau_max
            hi += abs(d) * pop.tau_max
    return lo, hi
