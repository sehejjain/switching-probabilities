"""Checks for stable and reversed switches in common-threshold choice rules."""
import itertools
import resource
from decimal import Decimal as D, localcontext
from fractions import Fraction as F


def project(scores):
    ordered = sorted(scores, reverse=True)
    for count in range(len(scores), 0, -1):
        threshold = (sum(ordered[:count])-1)/count
        if ordered[count-1] > threshold:
            return tuple(max(F(0), score-threshold) for score in scores)
    raise AssertionError("empty support")


def threshold(scores, exponent, unit, steps):
    upper = max(scores)
    lower = upper-unit
    midpoint = (lower+upper)/2
    for _ in range(steps):
        midpoint = (lower+upper)/2
        if sum((score-midpoint)**exponent for score in scores if score > midpoint) > unit:
            lower = midpoint
        else:
            upper = midpoint
    return midpoint


def quadratic_share(scores):
    # Solve the quadratic explicitly on each candidate active prefix.
    ordered = sorted(scores, reverse=True)
    for k in range(1, len(scores) + 1):
        active = ordered[:k]
        mean = sum(active) / k
        budget = 1 - sum((x - mean) ** 2 for x in active)
        if budget < 0:
            continue
        t = mean - (budget / k).sqrt()
        if t <= active[-1] and (k == len(scores) or t >= ordered[k]):
            return max(D(0), scores[0] - t) ** 2
    raise AssertionError("missing quadratic threshold")


def probabilities(scores, power):
    cut = threshold(scores, power, D(1), 240)
    return tuple((x-cut)**power if x > cut else D(0) for x in scores)


def check_original_example():
    a, b = D(3)/5, D(5)/D(39).sqrt()
    u = (D(0), a, a, D(0))
    v = (D(0), b, D(0), D(0))
    w = tuple(map(max, u, v))
    for scores, integers in [(u,(1,49,49,1)), (v,(1,36,1,1)), (w,None)]:
        p = probabilities(scores, D(2))
        if integers:
            for k, numerator in enumerate(integers):
                assert abs(p[k] - D(numerator)/sum(integers)) < D("1e-64")
        for k in range(4):
            moved = scores[k:] + scores[:k]
            assert abs(p[k]-quadratic_share(moved)) < D("1e-64")
    assert F(25,39)+F(9,25) == F(976,975) > 1
    assert probabilities(w,D(2))[0] == 0
    print("Four-choice example checked by bisection and quadratic active-set solve")


def check_triple(n, power, interior):
    # Put B,C first, followed by the group of n-2 unchanged alternatives.
    zeta = D(1)/50
    half = D(1)/2
    def score(mass):
        return mass**(1/power)

    a = score(half-zeta**2)
    d = score(half+zeta)
    e = score(half-3*zeta)
    b = score(half+zeta/2)
    c = score(half-zeta/2-zeta**5 if interior else half-zeta/4)
    assert a < b < d and e < c < a
    zeros = (D(0),)*(n-2)
    profiles = [(a,a)+zeros, (b,c)+zeros, (d,e)+zeros]
    p, s, q = [probabilities(x,power) for x in profiles]
    assert min(p+q) > 0 and q[2] > p[2]
    assert p[0]*q[2] > 10*p[2]*q[0]
    assert sum(s[2:]) < p[2]/100 and (s[2]>0) == interior
    # For each support point realize the intended winners directly and
    # reconstruct all n coordinates, including individual group labels.
    marginals = [[D(0)]*n for _ in profiles]
    paths = {}
    def assign(mass, offsets):
        assert mass >= 0
        shock = [offsets.get(k, D(-10)) for k in range(n)]
        winners = []
        for t, row in enumerate(profiles):
            scores = [x+y for x,y in zip(row,shock)]
            assert scores.count(max(scores)) == 1
            winner = scores.index(max(scores))
            winners.append(winner)
            marginals[t][winner] += mass
        paths[tuple(winners)] = paths.get(tuple(winners),D(0)) + mass

    assign(p[0],{0:0})
    assign(q[1],{1:0})
    assign(p[1]-s[1],{0:0,1:(b-c)/2})
    assign(q[0]-s[0],{0:0,1:((b-c)+(d-e))/2})
    for k in range(2,n):
        assign(s[k],{k:0})
        assign(p[k]-s[k],{k:(a+b)/2,0:0})
        assign(q[k]-s[k],{k:(c+e)/2,1:0})
    for row, goal in zip(marginals,(p,s,q)):
        assert max(abs(x-y) for x,y in zip(row,goal)) < D("1e-63")
    for (first, middle, last), mass in paths.items():
        if mass and first >= 2 and last != 0:
            assert middle >= 2


def winning_intervals(scores, edge):
    # Restrict each score minus a uniform edge point to a line segment.
    left, right = edge
    intercept = list(scores)
    intercept[left] -= 1
    slope = [int(k==left)-int(k==right) for k in range(3)]
    intervals = []
    for i in range(3):
        lower, upper = F(0), F(1)
        for j in range(3):
            if i == j:
                continue
            crossing = (intercept[j]-intercept[i])/(slope[i]-slope[j])
            if slope[i]>slope[j]:
                lower = max(lower, crossing)
            else:
                upper = min(upper, crossing)
        intervals.append((lower, upper))
    return intervals


def edge_joint(p, q):
    joint = [[F(0) for j in range(3)] for i in range(3)]
    for edge in itertools.combinations(range(3),2):
        start = winning_intervals(p,edge)
        end = winning_intervals(q,edge)
        for i,(a,b) in enumerate(start):
            for j,(c,d) in enumerate(end):
                joint[i][j] += max(F(0),min(b,d)-max(a,c))/3
    assert [sum(row) for row in joint] == list(p)
    assert [sum(col) for col in zip(*joint)] == list(q)
    return joint


def check_sparsemax():
    grid = [(F(i,12),F(j,12),F(12-i-j,12))
            for i in range(1,11) for j in range(1,12-i)]
    reversed_cells = 0
    max_mass = F(0)
    for p,q in itertools.product(grid,repeat=2):
        joint = edge_joint(p,q)
        for i in range(3):
            hybrid = [max(p[k]-p[i],q[k]-q[i]) for k in range(3)]
            assert joint[i][i] == project(hybrid)[i]
            for j in range(3):
                mass = joint[i][j]
                if i == j or mass == 0 or p[i]*q[j] >= p[j]*q[i]:
                    continue
                reversed_cells += 1
                max_mass = max(mass,max_mass)
                assert q[j]-q[i] > p[j]-p[i]
                initial, source, target = (p,i,j) if p[i]<p[j] else (q,j,i)
                pair_mass = initial[source]+initial[target]
                gap = (initial[target]-initial[source])/pair_mass
                assert mass <= min(initial[source], (1-pair_mass)*gap/3)
                assert (5-mass)**2 > 24
    assert (reversed_cells, max_mass) == (264, F(1, 12))
    print("Sparsemax ordered profile pairs",len(grid)**2,
          "positive strict-reversal cells",reversed_cells,"grid maximum",max_mass)

    # Strict, full-support rational approximation to the analytic optimizer.
    d = F(550510257,10**9)
    s = 2*d/(3-d)
    delta = F(1,10**10)
    p = (s*(1-d)/2,s*(1+d)/2,1-s)
    q = ((1-d)/2+delta,(1+d)/2-2*delta,delta)
    assert q[1]*p[0] < q[0]*p[1] and min(p+q)>0
    mass = edge_joint(p,q)[0][1]
    assert F(10102051,10**8) < mass and (5-mass)**2>24
    print("Sparsemax near-extremal strict switch mass",mass)


def check_quadratic_sequence():
    # Direct probability inputs converge to the lower certificate's endpoint.
    a, s = D("0.389594"), D("0.663724")
    for n in (3,4):
        tiny = D("1e-18")
        p = [(a*s)**2,(1-a*a)*s*s,1-s*s-(n-3)*tiny] + [tiny]*(n-3)
        q = [a*a+tiny,1-a*a-(n-1)*tiny] + [tiny]*(n-2)
        assert sum(p)==sum(q)==1 and min(p+q)>0 and q[1]*p[0] < q[0]*p[1]
        u = [x.sqrt()-p[0].sqrt() for x in p]
        v = [x.sqrt()-q[0].sqrt() for x in q]
        assert v[1]>u[1] and all(y<x for x,y in zip(u[2:],v[2:]))
        w = list(map(max,u,v))
        lost = p[0]-quadratic_share(w)
        assert abs(lost-(p[0]-probabilities(w,D(2))[0])) < D("1e-63")
        assert D("0.032904") < lost < D("0.032905")
        print("1.5-entmax",n,"choices, strict switch mass",round(lost,16))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    resource.setrlimit(resource.RLIMIT_CPU,(120,120))
    with localcontext() as ctx:
        ctx.prec = 90
        check_original_example()
        settings = list(itertools.product(
            [3,4,5,12],map(D,["0.75","1","1.25","1.5","2","3","4.5","8","32"]),
            [False,True]))
        for setting in settings:
            check_triple(*setting)
        print("Strict-winner finite reconstructions",len(settings))
        check_sparsemax()
        check_quadratic_sequence()
