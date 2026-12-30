"""Finite design checks using exact arithmetic and strict utility feasibility."""
import itertools as it
import resource
from fractions import Fraction as F


def normalize(numbers):
    total = sum(numbers)
    return tuple(F(x,total) for x in numbers)


def envelope(p, q, i, j, t):
    return [max(a/p[i], t*b/q[j]) for a,b in zip(p,q)]


def star_cell(p, q, i, j):
    """Integrate the exponential race exactly between slope changes."""
    left = p[j]/p[i]
    right = q[j]/q[i]
    if i == j:
        return 1/sum(envelope(p,q,i,i,F(1)))
    if right <= left:
        return F(0)
    knots = {a*q[j]/(b*p[i]) for a,b in zip(p,q)}
    points = sorted(t for t in knots if left <= t <= right)
    assert points[0]==left and points[-1]==right
    def total(t):
        return sum(envelope(p,q,i,j,t))
    return sum((b-a)/(total(a)*total(b)) for a,b in zip(points,points[1:]))


def check_weak_example():
    rows = [normalize(weights) for weights in ((1,1,1),(2,2,3),(1,2,3))]
    types = {"AAA":7, "AAC":3, "ACC":4, "BAB":2, "BBB":12, "CCC":14}
    for t,expected in enumerate(rows):
        actual = [sum(n for path,n in types.items() if path[t]==label)
                  for label in "ABC"]
        assert normalize(actual) == expected and sum(actual) == 42
    for path in types:
        winners = ["ABC".index(label) for label in path]
        for a, b in it.combinations(range(3), 2):
            i,j = winners[a],winners[b]
            assert rows[b][j]*rows[a][i] >= rows[a][j]*rows[b][i]
    middle = sum(F(n,42) for path,n in types.items() if path[0]==path[2]=="B")
    assert middle == F(1,3) and star_cell(rows[0],rows[2],1,1)==F(2,7)
    print("Middle diagonal under full CS 2/7, weak example",middle)


def path(p, q, t):
    return normalize([max(t*x, y) for x, y in zip(p, q)])


def graph_dimension(labels, edges):
    # Count components using a separate vertex for each copy of a label.
    n = len(labels)
    components = [{k} for k in range(2*n)]
    for i, j in edges:
        src = next(c for c in components if i in c)
        dst = next(c for c in components if n+j in c)
        if src != dst:
            components.remove(dst)
            src.update(dst)
    return len(edges) - 2*n + len(components)


def directions(labels, p, q, design):
    growth = [b/a for a, b in zip(p, q)]
    edges = {(i, j) for i, j in it.product(labels, repeat=2)
             if growth[i] < growth[j] or
             (i == j and path(p, q, growth[i]) not in design)}
    d = graph_dimension(labels, edges)
    variable = {e for e in edges if graph_dimension(labels, edges - {e}) < d}
    return d, variable


def stable_assignments(labels, design):
    # Each deterministic type must obey the ratio comparisons at every pair.
    def grow(winners):
        if len(winners) == len(design):
            yield winners
            return
        a = design[len(winners)]
        for j in labels:
            if all(i == j or b[i]*a[j] > b[j]*a[i]
                   for b, i in zip(design, winners)):
                yield from grow(winners+(j,))
    yield from grow(())


def strict_log_realization(labels, design, winners):
    # A winner i at b implies W_j/W_i < b_i/b_j. A strict solution
    # exists precisely when each directed cycle has product above 1.
    active = sorted(set(winners))
    upper = {(i, j): min(b[i]/b[j] for b, w in zip(design, winners) if w == i)
             for i, j in it.permutations(active, 2)}
    for size in range(2, len(active)+1):
        for subset in it.combinations(active, size):
            for tail in it.permutations(subset[1:]):
                cycle = subset[:1]+tail
                total = F(1)
                for a, b in zip(cycle, cycle[1:]+cycle[:1]):
                    total *= upper[a, b]
                if total <= 1:
                    return False
    return True


def extend(basis, vector):
    # Row reduction over the rationals. Use only nonzero entries.
    v = dict(vector)
    while v:
        key = min(v)
        factor = v[key]
        if key not in basis:
            basis[key] = {k: F(x, factor) for k, x in v.items()}
            return True
        for k, x in basis[key].items():
            v[k] = v.get(k, 0)-x*factor
            if not v[k]:
                del v[k]
    return False


def rank_test(labels, design, choices):
    # Rank([margins; target])-rank(margins) is the dimension
    # of the image of the margin kernel in the target table.
    basis = {}
    for j in range(len(design)):
        for i in labels:
            extend(basis, {k: 1 for k, w in enumerate(choices) if w[j] == i})
    before = len(basis)
    cells = {}
    for edge in it.product(labels, repeat=2):
        cells[edge] = {k: 1 for k, w in enumerate(choices) if w[:2] == edge}
    moving = {e for e, row in cells.items() if extend(basis.copy(), row)}
    for row in cells.values():
        extend(basis, row)
    return len(basis)-before, moving


def check_dimensions():
    totals = [0, 0, 0, 0]
    examples = [
        ((1, 1, 1), (1, 2, 3)),
        ((1, 1, 1, 1), (1, 1, 3, 3)),
        ((1, 1, 1, 1), (1, 2, 2, 3)),
        ((2, 1, 3, 2), (2, 2, 6, 8)),
        ((1, 2, 3, 4), (4, 3, 2, 1)),
        ((1, 1, 1, 1, 1), (1, 2, 3, 4, 5)),
        ((2, 3, 2, 1, 2), (2, 6, 4, 2, 8)),
        ((1, 1, 1, 1, 1), (1, 1, 2, 2, 3)),
    ]
    for n in range(3, 6):
        for growth_bits in it.product((0, 1), repeat=n-1):
            if any(growth_bits):
                left = tuple(3+(k*7)%5 for k in range(n))
                growth = list(it.accumulate(growth_bits, initial=1))
                examples.append((left, tuple(a*g for a, g in zip(left, growth))))
    examples.append(((4, 8, 1), (1, 4, 8)))
    for left, right in examples:
        p, q = normalize(left), normalize(right)
        labels = range(len(p))
        levels = sorted({b/a for a, b in zip(p, q)})
        interior = [path(p, q, t) for t in levels[1:-1]]
        other = normalize([2+i*i for i in labels])
        if left == (4, 8, 1):
            other = normalize((8, 1, 4))
            triple = (p, q, other)
            assert (0, 1, 2) in list(stable_assignments(labels, triple))
            assert not strict_log_realization(labels, triple, (0, 1, 2))
        for flags in it.product((False, True), repeat=len(interior)+1):
            design = list(dict.fromkeys([p, q]+[b for b, keep in zip(
                interior+[other], flags) if keep]))
            predicted = directions(labels, p, q, design)
            joint = list(stable_assignments(labels, design))
            strict = [w for w in joint if strict_log_realization(labels, design, w)]
            assert strict
            assert rank_test(labels, design, strict) == predicted
            assert rank_test(labels, design, joint) == predicted
            totals[0] += 1
            totals[1] += len(joint)
            totals[2] += len(strict)
            totals[3] += len(p)**2
    assert totals[1] > totals[2]
    assert totals == [164, 3535, 3530, 3448]
    print("Designs, stable types, strict utility types, classified cells", *totals)

def path_decomposition(p, q):
    labels = range(len(p))
    growth = [b/a for a, b in zip(p, q)]
    grid = sorted(set(growth), reverse=True)
    breaks = [path(p, q, t) for t in grid]
    table = [[F(0) for j in labels] for i in labels]
    for i in labels:
        table[i][i] = min(b[i] for b in breaks)
    for a, b in zip(breaks, breaks[1:]):
        donors = {i: a[i]-b[i] for i in labels if a[i] > b[i]}
        receivers = {j: b[j]-a[j] for j in labels if b[j] > a[j]}
        flow = sum(donors.values())
        assert flow == sum(receivers.values()) and flow > 0
        for i, j in it.product(donors, receivers):
            assert growth[i] < growth[j]
            table[i][j] += donors[i]*receivers[j]/flow
    for i, j in it.product(labels, repeat=2):
        assert table[i][j] == star_cell(p, q, i, j)
    return len(grid)-1


def check_paths():
    total = arcs = cells = 0
    minima = [0, 0, 0]
    for n in range(3, 9):
        labels = range(n)
        for rises in it.product((0, 1), repeat=n-1):
            if not any(rises):
                continue
            growth = list(it.accumulate(rises, initial=1))
            p = normalize([i+1 for i in labels])
            q = normalize([a*b for a, b in zip(p, growth)])
            total += 1
            arcs += path_decomposition(p, q)
            cells += n*n
            sizes = [growth.count(g) for g in sorted(set(growth))]
            need = 0 if len(sizes) == 2 and min(sizes) == 1 else (
                1 if len(sizes) == 3 and sizes[0] == sizes[-1] == 1 else 2)
            minima[need] += 1
            tests = {p, q}
            if directions(labels, p, q, tests)[0] == 0:
                assert need == 0
            else:
                single = {path(p, q, q[i]/p[i]) for i in labels}
                works = [b for b in single if not directions(labels,p,q,tests|{b})[0]]
                assert len(works) == (need == 1)
                assert need != 0
    assert (total, arcs, cells) == (246, 768, 12845)
    print("Positive growth patterns, arcs, integrated cells", total, arcs, cells)
    print("Zero, one, no finite additional count", *minima)


def signed_product(n, first, second, swapped=False):
    # Multiplicative coordinates approximate a small interval construction
    # by points. Only the relative order is relevant to these tests.
    neg = [first]+[i for i in range(n) if i != first]
    pos = [second]+[i for i in range(n) if i != second]
    for signs in it.product((0, 1), repeat=n):
        values = [F(10000+(1+pos.index(i) if up else -1-neg.index(i)), 10000)
                  for i, up in enumerate(signs)]
        if swapped:
            values[first], values[second] = values[second], values[first]
        yield tuple(values), (-1)**sum(signs)


def antisymmetric(n):
    return list(signed_product(n, 0, 1))+[
        (z, -mass) for z, mass in signed_product(n, 0, 1, True)]


def winner(point):
    return point.index(max(point))


def check_signs():
    targets = contrasts = 0
    for n in range(2, 8):
        for i, j in it.permutations(range(n), 2):
            points = list(signed_product(n, i, j))
            for k in range(n):
                assert sum(m for z, m in points if winner(z)==k) == (k==i)-(k==j)
                projection = {}
                for z, m in points:
                    reduced = z[:k]+z[k+1:]
                    projection[reduced] = projection.get(reduced, 0)+m
                assert not any(projection.values())
            targets += 1
    for a, b in it.product(range(2, 5), repeat=2):
        table = [[0]*b for _ in range(a)]
        for ratio in (F(1,2), F(99999,100000), F(100001,100000), F(2)):
            marginals = [0]*(a+b)
            for (x, mu), (y, nu) in it.product(antisymmetric(a), antisymmetric(b)):
                label = winner(x+tuple(ratio*z for z in y))
                marginals[label] += mu*nu
                if ratio == 2:
                    table[winner(x)][winner(y)] += mu*nu
            assert not any(marginals)
            contrasts += 1
        for i, j in it.product(range(a), range(b)):
            assert table[i][j] == 4*((i==0)-(i==1))*((j==0)-(j==1))
    assert (targets, contrasts) == (112, 36)
    print("Signed target directions, path cancellations", targets, contrasts)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    check_weak_example()
    check_dimensions()
    check_paths()
    check_signs()
