"""Exact identification and experimental design for aggregate choice shares.

Supply nonnegative counts, Fractions or decimal strings, in one label order.
Indices are zero-based. A design contains only the additional observations.
See README.md for examples and the distinction between a benchmark and a
point-identified probability.
"""
from fractions import Fraction as F


def _numbers(values):
    if any(isinstance(x, float) for x in values):
        raise TypeError("use integer counts, Fractions or strings instead of floats")
    return tuple(F(x) for x in values)


def shares(values):
    """Normalize a nonzero vector of nonnegative exact weights."""
    vector = _numbers(tuple(values))
    total = sum(vector)
    if not total or min(vector) < 0:
        raise ValueError("expected nonnegative weights with positive total")
    return tuple(x/total for x in vector)


def _settings(p, q, extra=()):
    p, q = shares(p), shares(q)
    others = {shares(x) for x in extra}
    if len(p) != len(q) or any(len(x) != len(p) for x in others):
        raise ValueError("use the same labels and order at every setting")
    if p == q:
        raise ValueError("the target settings must be distinct")
    return p, q, others | {p, q}


def _retention(p, q, i):
    return shares(max(x/p[i], y/q[i]) for x, y in zip(p, q))


def _segments(p, q):
    cuts = sorted({y/x for x, y in zip(p, q) if x and y}, reverse=True)
    chain = [p] + [shares(max(t*x, y) for x, y in zip(p, q))
                   for t in cuts] + [q]
    for x, y in zip(chain, chain[1:]):
        if x == y:
            continue
        losing = {i: a-b for i, (a, b) in enumerate(zip(x, y)) if a > b}
        gaining = {i: b-a for i, (a, b) in enumerate(zip(x, y)) if b > a}
        h = sum(losing.values())
        start = sum(x[i] for i in gaining)
        yield ({i: z/h for i, z in losing.items()},
               {j: z/h for j, z in gaining.items()}, start, start+h)


def _empty_table(p):
    return [[F(0) for _ in p] for _ in p]


def _benchmark(p, q):
    table = _empty_table(p)
    for i, x in enumerate(p):
        table[i][i] = x
    for a, b, s, t in _segments(p, q):
        for i in a:
            table[i][i] -= (t-s)*a[i]
            for j in b:
                table[i][j] += (t-s)*a[i]*b[j]
    return tuple(map(tuple, table))


def _cycles(n, edges):
    # A spanning forest and the path closed by each remaining edge.
    # Vertex n+j means column j. Unused isolated vertices do no harm.
    forest = [[] for _ in range(2*n)]
    for i, j in sorted(edges):
        parent = {i: None}
        todo = [i]
        while todo:
            v = todo.pop()
            for w in forest[v]:
                if w not in parent:
                    todo.append(w)
                    parent[w] = v
        if n+j not in parent:
            forest[i].append(n+j)
            forest[n+j].append(i)
            continue
        cycle, v = [(i, j)], n+j
        while v != i:
            w = parent[v]
            cycle.append((min(v, w), max(v, w)-n))
            v = w
        yield tuple(cycle)


def analyze(p, q, extra=(), *, weak=False):
    """Give the affine dimension, missing retention settings and identified cells.

    None in the fixed table means unidentified. A zero is a fixed zero.
    Minimum refers to additional observations needed from the supplied design.
    None as a minimum means that no finite extension identifies the table.
    """
    p, q, observed = _settings(p, q, extra)
    edges, missing, strict = set(), set(), set()
    for i, x in enumerate(p):
        if not x:
            continue
        for j, y in enumerate(q):
            if not y:
                continue
            gap = x*y-p[j]*q[i]
            if gap > 0:
                strict.add((i, j))
                edges.add((i, j))
            elif weak and not gap:
                edges.add((i, j))
            elif i == j and not weak:
                b = _retention(p, q, i)
                if b not in observed:
                    missing.add(b)
                    edges.add((i, i))
    cycles = tuple(_cycles(len(p), edges))
    free = set().union(*cycles)
    benchmark = _benchmark(p, q)
    fixed = tuple(tuple(None if (i, j) in free else x
                        for j, x in enumerate(row)) for i, row in enumerate(benchmark))
    impossible = bool(cycles) if weak else any(_cycles(len(p), strict))
    return dict(dimension=len(cycles), fixed=fixed, benchmark=benchmark,
                cycles=cycles, missing_retention=None if weak else tuple(sorted(missing)),
                minimum=None if impossible else len(missing))


def identified_value(result, coefficients):
    """Return the exact common expected coefficient or None if it varies."""
    table = result["benchmark"]
    c = tuple(_numbers(tuple(row)) for row in coefficients)
    if len(c) != len(table) or any(len(row) != len(table) for row in c):
        raise ValueError("expected a square array of coefficients, one per cell")
    for cycle in result["cycles"]:
        if sum((-1)**k*c[i][j] for k, (i, j) in enumerate(cycle)):
            return None
    return sum(a*x for row, weights in zip(table, c) for a, x in zip(row, weights))


def plan(p, q, m):
    """Return additional settings, common lower bounds and a TV width bound.

    The guarantee requires full stability and exact implementation of the
    returned settings. Lower bounds need not be sharp.
    """
    if type(m) is not int or m < 1:
        raise ValueError("m must be a positive integer")
    p, q, observed = _settings(p, q)
    n = sum(bool(x or y) for x, y in zip(p, q))
    marks, lower = set(), _empty_table(p)
    for i in range(len(p)):
        if p[i] and q[i]:
            b = _retention(p, q, i)
            marks.add(b)
            lower[i][i] = b[i]
    for a, b, left, right in _segments(p, q):
        if min(len(a), len(b)) == 1:
            for i in a:
                for j in b:
                    lower[i][j] += (right-left)*a[i]*b[j]
            continue
        grid = {F(k, 2*m) for k in range(1, 2*m) if left < F(k, 2*m) < right}
        points = sorted(grid | {left, right})
        for lo, hi in zip(points, points[1:]):
            reverse = lo >= F(1, 2)
            if reverse:
                start, end, src, dst = 1-hi, 1-lo, b, a
            else:
                start, end, src, dst = lo, hi, a, b
            for z in (start, end):
                y = tuple((1-z)*src.get(i, 0)+z*dst.get(i, 0)
                          for i in range(len(p)))
                marks.add(y)
            for j in dst:
                weights = list(y)
                weights[j] = (1-end)*start*dst[j]/(1-start)
                r = shares(weights)
                marks.add(r)
                for i in src:
                    row, col = (j, i) if reverse else (i, j)
                    lower[row][col] += r[i]-y[i]
    marks = tuple(sorted(marks-observed))
    gap = 1-sum(map(sum, lower))
    assert 0 <= gap <= F(1, m)
    assert len(marks) <= 1+(n+1)*(2*m+2*(n-1))
    return dict(settings=marks, lower=tuple(map(tuple, lower)), diameter_bound=gap)


if __name__ == "__main__":
    p, q = (1, 1, 1, 1), (1, 1, 3, 3)
    result = analyze(p, q)
    print("Route example, dimension", result["dimension"],
          "finite identification", result["minimum"] is not None)
    print("Benchmark 1 to 3", result["benchmark"][0][2],
          "identified", result["fixed"][0][2] is not None)
    for m in (1, 8, 64):
        design = plan(p, q, m)
        print("m", m, "extra settings", len(design["settings"]),
              "TV bound", round(float(design["diameter_bound"]), 8))
