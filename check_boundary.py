"""Cross-check sparse supports, graph predictions and nearby comparisons."""
import itertools as it
import resource
from fractions import Fraction as F

from check_design import graph_dimension, normalize, path, rank_test


def endpoint_cases(n):
    # Ordered blocks of exits, common options and entrants.
    for out in range(n):
        for new in range(min(n-out+1, n)):
            common = n-out-new
            for steps in it.product((0, 1), repeat=max(0, common-1)):
                if not out and not new and not any(steps):
                    continue
                levels = list(it.accumulate(steps, initial=1))[:common]
                left = [i+1 for i in range(n-new)]+[0]*new
                right = [0]*out + [left[out+k]*r for k, r in enumerate(levels)]
                right += list(range(1, new+1))
                yield normalize(left), normalize(right)


def support(x):
    return [i for i, value in enumerate(x) if value]


def assignments(design, weak):
    eligible = list(map(support, design))

    def grow(winners):
        t = len(winners)
        if t == len(design):
            yield winners
            return
        a = design[t]
        for j in eligible[t]:
            for b, i in zip(design, winners):
                if i != j:
                    diff = b[i]*a[j]-b[j]*a[i]
                    if diff < 0 or (not weak and not diff):
                        break
            else:
                yield from grow(winners+(j,))
    return list(grow(()))


def strict_weights(design, winners):
    # Multiplicative difference constraints with missing competitors.
    active = sorted(set(winners))
    upper = {}
    for a, i in zip(design, winners):
        for j in active:
            if i != j and a[j]:
                r = a[i]/a[j]
                upper[i, j] = min(upper.get((i, j), r), r)
    for k in active:
        for i in active:
            for j in active:
                if (i, k) in upper and (k, j) in upper:
                    bound = upper[i, k]*upper[k, j]
                    upper[i, j] = min(upper.get((i, j), bound), bound)
                    if i == j and upper[i, j] <= 1:
                        return False
    return True


def graph(design, weak):
    p, q = design[:2]
    labels = range(len(p))
    edges = set()
    for i, j in it.product(support(p), support(q)):
        lhs, rhs = p[i]*q[j], p[j]*q[i]
        if lhs > rhs or (weak and lhs == rhs):
            edges.add((i, j))
        if not weak and i == j and path(p, q, q[i]/p[i]) not in design:
            edges.add((i, i))
    d = graph_dimension(labels, edges)
    moving = {e for e in edges if graph_dimension(labels, edges-{e}) < d}
    return d, moving


def rank_controls():
    cases = checked = cells = total_weak = total_strict = 0
    allocations = [0, 0, 0]
    for n in range(2, 6):
        for p, q in endpoint_cases(n):
            if all(p) and all(q):
                continue
            cases += 1
            interior = list(dict.fromkeys(
                path(p, q, y/x) for x, y in zip(p, q) if x and y))
            interior = [a for a in interior if a != p and a != q]
            # Read the classification independently of the graph.
            factors = [y/x if x else None for x, y in zip(p, q)]
            sizes = [len(list(g)) for _, g in it.groupby(factors)]
            need = 0 if len(sizes) == 2 and min(sizes) == 1 else (
                1 if len(sizes) == 3 and sizes[0] == sizes[-1] == 1 else 2)
            allocations[need] += 1
            assert (not graph([p, q], False)[0]) == (need == 0)
            assert (not graph([p, q]+interior, False)[0]) == (need < 2)

            augmented = [tuple(a)+(F(0),) for a in [p, q]+interior]
            augmented += [normalize([i*i+1 for i in range(n+1)])]
            experiments = [[p, q], [p, q]+interior, augmented]
            if interior:
                experiments.append([p, q]+interior[:-1]+[
                    normalize([int(i != 1)*(i+2) for i in range(n)])])
            for design in set(tuple(dict.fromkeys(z)) for z in experiments):
                labels = range(len(design[0]))
                checked += 1
                cells += len(labels)**2
                stable = assignments(design, False)
                strict = [w for w in stable if strict_weights(design, w)]
                assert strict
                total_strict += len(strict)
                assert rank_test(labels, design, strict) == graph(design, False)
                assert rank_test(labels, design, stable) == graph(design, False)
                weak = assignments(design, True)
                total_weak += len(weak)
                assert rank_test(labels, design, weak) == graph(design, True)
                assert (not graph(design, True)[0]) == (
                    n == 2 or min(len(support(p)), len(support(q))) == 1)
    assert (cases, checked, cells) == (78, 252, 5958)
    print("Sparse patterns, designs, cell positions", cases, checked, cells)
    print("Zero, one, no finite additional count", *allocations)
    print("Strictly realizable types, weak comparison types", total_strict, total_weak)

def probe_checks():
    tied = corners = arcs = outside = 0
    for n in range(3, 7):
        for p, q in endpoint_cases(n):
            if min(len(support(p)), len(support(q))) < 2:
                continue
            # Check the predicted directions of the two extremal comparisons.
            grid = {p, q}
            for x, y in zip(p, q):
                if x and y:
                    grid.add(path(p, q, y/x))
            inside = [a for a in grid if all(a)]
            for a in inside:
                for b in grid:
                    for i, j in it.permutations(range(n), 2):
                        if not b[i] or a[i]*b[j] != a[j]*b[i]:
                            continue
                        tied += 1
                        eps = F(1, 1000)
                        # An adverse copy can be either the first or second.
                        old = normalize([v*(1+eps*(k == j)) for k, v in enumerate(a)])
                        new = normalize([v*(1+eps*(k == i)) for k, v in enumerate(a)])
                        assert old[i]*b[j] < old[j]*b[i]
                        assert b[i]*new[j] < b[j]*new[i]
            for row in it.combinations(support(p), 2):
                for col in it.combinations(support(q), 2):
                    if not all(p[i]*q[j] > p[j]*q[i] for i in row for j in col):
                        continue
                    corners += 1
                    bot = max(q[i]/p[i] for i in row)
                    upinv = max(p[j]/q[j] for j in col)
                    high = 1/upinv if upinv else 2*bot+1
                    v = (bot+high)/2
                    b = path(p, q, v)
                    alpha = [b[i]/p[i] for i in row]
                    beta = [b[j]/q[j] for j in col]
                    assert alpha[0] == alpha[1] == v*beta[0] == v*beta[1] > 0
                    arcs += 1
                    for a in (p, q, path(p, q, bot), path(p, q, high)):
                        u = [a[i]/p[i] for i in row]
                        w = [v*a[j]/q[j] for j in col]
                        assert max(u) < min(w) or max(w) < min(u)
                        outside += 1
    print("Tied comparisons stressed in both directions", tied)
    print("Rectangles, interior collapses, separated comparisons", corners, arcs, outside)


def sparse_example():
    a = normalize([1, 1, 0])
    b = normalize([0, 1, 1])
    c = normalize([1, 1, 1])
    assert path(a, b, 1) == c
    assert graph([a, b], False)[0] == 1
    assert not graph([a, b, c], False)[0]
    assert graph([a, b, c], True)[0] == 1
    # Populations in input order (a,b,c) realize the two endpoints.
    low = {(0, 1, 0): 1, (0, 1, 1): 2, (1, 2, 0): 1, (1, 2, 2): 2}
    high = {(0, 2, 0): 1, (0, 2, 2): 2, (1, 1, 0): 1, (1, 1, 1): 2}
    weak = assignments([a, b, c], True)
    for pop in (low, high):
        assert set(pop).issubset(set(weak))
        for u, share in enumerate((a, b, c)):
            assert normalize([sum(m for w, m in pop.items() if w[u] == i)
                              for i in range(3)]) == share
    print("Sparse middle retention fully stable 1/3, weak extremes 0 and 1/2")


def check_switch_test():
    from check_switches import winning_intervals, project
    # Compute actual joint positivity directly from the three uniform edges,
    # including sparse scores that are not probability vectors.
    edges = list(it.combinations(range(3), 2))
    profiles = [(F(0), F(a, 4), F(b, 4))
                for a, b in it.product(range(-5, 6), repeat=2)]
    inputs = [(u, project(u), [winning_intervals(u, e) for e in edges])
              for u in profiles]
    inspected = positive = rejected = boundary = 0
    for (u, p, first), (v, q, second) in it.product(inputs, repeat=2):
        shift = [v[k]-u[k] for k in range(3)]
        for i, j in it.permutations(range(3), 2):
            possible = any(max(a[i][0], b[j][0]) < min(a[i][1], b[j][1])
                           for a, b in zip(first, second))
            predicted = shift[i] < shift[j]
            if predicted:
                t = min(shift[j], max(shift[i], v[j]-u[i]))
                w = [max(u[k], v[k]-t) for k in range(3)]
                cut = min(w[i], w[j])
                mass = sum(max(z-cut, 0) for z in w)
                predicted = mass < 1
                boundary += int(mass == 1)
                rejected += int(not predicted)
            assert predicted == possible
            if min(p) > 0 and min(q) > 0:
                assert possible == (shift[i] < shift[j])
            inspected += 1
            positive += int(possible)
    assert (inspected, positive, rejected, boundary) == (87846, 26636, 13734, 4206)
    print("Sparsemax cells, switches, blocked ordered cells, exact boundaries",
          inspected, positive, rejected, boundary)


def check_four_choice():
    u, v = (1, 5, 6, 13), (2, 7, 13, 3)
    assert sum(x*x for x in u) == sum(x*x for x in v) == 231
    shifts = [y-x for x, y in zip(u, v)]
    odds = [F(y*y, x*x) for x, y in zip(u, v)]
    assert sorted(range(4), key=shifts.__getitem__) == [3, 0, 1, 2]
    assert sorted(range(4), key=odds.__getitem__) == [3, 1, 0, 2]
    inversions = [(i, j) for i, j in it.permutations(range(4), 2)
                  if shifts[i] < shifts[j] and odds[i] >= odds[j]]
    assert inversions == [(0, 1)]
    i, j = inversions[0]
    cut = min(shifts[j], max(shifts[i], v[j]-u[i]))
    w = [max(x, y-cut) for x, y in zip(u, v)]
    assert cut == 2 and w == [1, 5, 11, 13]
    assert sum(max(x-w[i], 0)**2 for x in w) == 260
    # Check the inactive coordinates with a separate active-set routine.
    from check_switches import quadratic_share
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 80
        scores = [Decimal(x)/Decimal(231).sqrt() for x in w]
        assert quadratic_share(scores) == 0
    print("Quadratic four-choice inversion blocked at mass 260/231")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    rank_controls()
    probe_checks()
    sparse_example()
    check_switch_test()
    check_four_choice()
