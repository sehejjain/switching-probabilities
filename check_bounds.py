"""Exact checks for the one-setting example and uniform approximation design."""
import itertools as it
import resource
from fractions import Fraction as F

from check_boundary import assignments, endpoint_cases, graph
from check_design import normalize, path
from switching import analyze, identified_value, plan


def example():
    # Order of observations in each type is p, r, q. Labels are one-based here.
    p, r, q = map(normalize, ((1, 1, 1, 1), (1, 3, 3, 3), (1, 1, 3, 3)))
    choices = assignments((p, r, q), False)
    admissible = {''.join(str(i+1) for i in w) for w in choices}
    assert len(admissible) == 11
    for k in (0, 1):
        population = {"111": 4, "121": 1, "123": k, "124": 1-k,
                      "133": 2, "144": 2, "222": 5, "223": 3-k,
                      "224": 2+k, "333": 10, "444": 10}
        assert set(population) == admissible
        assert sum(population.values()) == 40
        for t, expected in enumerate((p, r, q)):
            assert normalize([sum(m for w, m in population.items() if w[t] == j)
                              for j in '1234']) == expected
        cell = sum(m for w, m in population.items() if w[0]+w[2] == "13")
        assert F(cell, 40) == (F(1, 20), F(3, 40))[k]
    print("Four choices: sharp range after one extra setting 1/20 to 3/40")


def steps(p, q):
    # Use distinct finite breakpoints in order from p to q.
    levels = sorted({b/a for a, b in zip(p, q) if a and b}, reverse=True)
    chain = list(dict.fromkeys([p] + [path(p, q, t) for t in levels] + [q]))
    for x, y in zip(chain, chain[1:]):
        loss = [max(F(0), a-b) for a, b in zip(x, y)]
        gain = [max(F(0), b-a) for a, b in zip(x, y)]
        assert sum(loss) == sum(gain) > 0
        alpha, beta = normalize(loss), normalize(gain)
        start = sum(a for a, b in zip(x, y) if a < b)
        end = start + sum(loss)
        assert mix(alpha, beta, start) == x
        assert mix(alpha, beta, end) == y
        yield alpha, beta, start, end


def mix(alpha, beta, t):
    return tuple((1-t)*a+t*b for a, b in zip(alpha, beta))


def one_step(alpha, beta, s, t):
    assert 0 <= s < t <= F(1, 2)
    x, y = mix(alpha, beta, s), mix(alpha, beta, t)
    h = t-s
    certified = F(0)
    for j, b in enumerate(beta):
        if not b:
            continue
        unscaled = list(y)
        unscaled[j] = (1-t)*s*b/(1-s)
        r = normalize(unscaled)
        assert sum(abs(v-w) for v, w in zip(r, y)) <= 4*h
        for i, a in enumerate(alpha):
            if not a:
                continue
            # On every possible realized triple, a loss of i from r to y
            # must start at i at x and end at j at y.
            for k in range(len(x)):
                if k != i:
                    assert r[i]*x[k] <= r[k]*x[i]
                if k != j:
                    assert r[i]*y[k] <= r[k]*y[i]
                if k != i:
                    assert r[k]*y[i] <= r[i]*y[k]
            mass = r[i]-y[i]
            assert mass == h*a*b*(1-t)/(1-s-h*b)
            assert 0 <= mass <= h*a*b
            certified += mass
    assert 0 <= h-certified <= 2*h*h
    return h-certified


def check_arcs():
    counts = [0]*5
    for n in range(2, 7):
        for p, q in endpoint_cases(n):
            counts[0] += 1
            for m in (1, 2, 5):
                length = gap = F(0)
                budget = 0
                for a, b, left, right in steps(p, q):
                    length += right-left
                    if min(sum(x > 0 for x in side) for side in (a, b)) == 1:
                        continue
                    cuts = sorted({left, right} | {F(k, 2*m) for k in range(1, 2*m)
                                                   if left < F(k, 2*m) < right})
                    for s, t in zip(cuts, cuts[1:]):
                        assert t-s <= F(1, 2*m)
                        if t <= F(1, 2):
                            gap += one_step(a, b, s, t)
                            counts[1] += 1
                        else:
                            gap += one_step(b, a, 1-t, 1-s)
                            counts[2] += 1
                        counts[3] += (s == 0)
                        counts[4] += (t == 1)
                        budget += 1
                assert length <= 1 and gap <= length/m
                assert budget <= 2*m + 2*(n-1)
    assert counts == [228, 373, 955, 132, 132]
    print("Endpoint patterns, forward, backward, starts at zero, ends at one", *counts)


def check_implementation():
    # The article implementation uses fundamental cycles. Compare against
    # component counts after removing each edge, then check the actual plans.
    tests = plans = 0
    for n in range(2, 7):
        trace = [[int(i == j) for j in range(n)] for i in range(n)]
        for p, q in endpoint_cases(n):
            probes = {path(p, q, y/x) for x, y in zip(p, q) if x and y} - {p, q}
            for extra, weak in it.product(([], sorted(probes)), (False, True)):
                answer = analyze(p, q, extra, weak=weak)
                d, moving = graph([p, q] + extra, weak)
                fixed = answer["fixed"]
                assert answer["dimension"] == d
                assert {(i, j) for i, j in it.product(range(n), repeat=2)
                        if fixed[i][j] is None} == moving
                assert (answer["minimum"] == 0) == (d == 0)
                if weak:
                    assert answer["minimum"] in (None, 0)
                else:
                    missing = probes-set(extra)
                    assert set(answer["missing_retention"]) == missing
                    assert (identified_value(answer, trace) is None) == bool(missing)
                    strict_dimension = graph([p, q] + list(probes), False)[0]
                    assert answer["minimum"] == (None if strict_dimension else len(missing))
                bench = answer["benchmark"]
                assert tuple(map(sum, bench)) == p
                assert tuple(map(sum, zip(*bench))) == q
                tests += 1
            for m in (1, 2, 5):
                result = plan(p, q, m)
                assert all(sum(a) == 1 and min(a) >= 0 for a in result["settings"])
                assert probes <= set(result["settings"])
                assert all(0 <= z <= cell for row, ref in zip(result["lower"], bench)
                           for z, cell in zip(row, ref))
                assert 0 <= result["diameter_bound"] <= F(1, m)
                plans += 1
    # Reordering alternatives and appending an unused label change no result.
    for perm in it.permutations(range(4)):
        p = (1, 1, 1, 1, 0)
        q = tuple((1, 1, 3, 3)[i] for i in perm)+(0,)
        obs = analyze(p, q, [(1, 1, 1, 1, 1)])
        assert obs["dimension"] == 1 and obs["minimum"] is None
        i, j = perm.index(0), perm.index(2)
        assert obs["fixed"][i][j] is None and obs["benchmark"][i][j] == F(1, 16)
        assert identified_value(obs, [[int(r == i and c == j) for c in range(5)]
                                      for r in range(5)]) is None
        assert identified_value(obs, [[int(r == c) for c in range(5)]
                                      for r in range(5)]) == F(3, 4)
        assert plan(p, q, 1)["diameter_bound"] == F(1, 20)
    print("Implementation comparisons, precision plans, permutations", tests, plans, 24)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    example()
    check_arcs()
    check_implementation()
