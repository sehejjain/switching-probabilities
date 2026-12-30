"""Bound the appendix supremum for r = 2 using integer arithmetic only.

Each coordinate is stored in units of 1/SCALE. A box is discarded only
when its largest possible initial share minus a certified lower bound on
its retained share lies strictly below the requested ceiling.
"""
import math
import resource

SCALE = 10**10
UNIT_SQUARED = SCALE**2
TARGET_DENOMINATOR = 10**6
CEILING = 32905
FLOOR = 32904


def ceil_sqrt(n):
    return 0 if n == 0 else math.isqrt(n - 1) + 1


def lower_residual(a, s):
    # d and m are nonincreasing in BOTH coordinates. Round them up at the
    # lower corner, so the untruncated mass polynomial dominates the actual
    # mass at every nonnegative candidate residual in the box.
    d = ceil_sqrt(UNIT_SQUARED - a*a) - a
    m = ceil_sqrt(UNIT_SQUARED - s*s) - a*s // SCALE
    if d*d + m*m >= UNIT_SQUARED:
        return 0
    discriminant = 3*UNIT_SQUARED - 2*(d*d - d*m + m*m)
    z = (math.isqrt(discriminant) - d - m) // 3
    assert z >= 0 and z*z + (z+d)**2 + (z+m)**2 <= UNIT_SQUARED
    return z


def lower_witness():
    a = 389594 * (SCALE // 10**6)
    s = 663724 * (SCALE // 10**6)
    z = 18428505 * (SCALE // 10**8)
    # Here round d, m down. The trial mass exceeds one, so z is an
    # upper bound on the positive residual for this feasible point.
    d = math.isqrt(UNIT_SQUARED - a*a) - a
    m = math.isqrt(UNIT_SQUARED - s*s) - (a*s + SCALE - 1) // SCALE
    assert 2*a*a < UNIT_SQUARED and s < SCALE
    assert d > 0 and m > 0
    assert z*z + (z+d)**2 + (z+m)**2 > UNIT_SQUARED
    loss_numerator = (a*s)**2 - z*z*UNIT_SQUARED
    assert TARGET_DENOMINATOR*loss_numerator > FLOOR*UNIT_SQUARED**2
    print("lower witness (a,s,z upper) /", SCALE, "=", (a,s,z))


def certify_upper():
    max_a = ceil_sqrt(UNIT_SQUARED // 2)
    limit = CEILING * UNIT_SQUARED**2
    pending = [(0, max_a, 0, SCALE, 0)]
    leaves = splits = max_depth = 0
    while pending:
        a0, a1, s0, s1, depth = pending.pop()
        max_depth = max(depth, max_depth)
        if 2*a0*a0 > UNIT_SQUARED:
            leaves += 1
            continue
        z = lower_residual(a0, s0)
        bound_numerator = (a1*s1)**2 - z*z*UNIT_SQUARED
        if TARGET_DENOMINATOR*bound_numerator < limit:
            leaves += 1
            continue
        if depth >= 32:
            raise RuntimeError("unproved box", a0, a1, s0, s1)
        amid, smid = (a0+a1)//2, (s0+s1)//2
        assert a0 < amid < a1 and s0 < smid < s1
        for left, right in ((a0, amid), (amid, a1)):
            for bottom, top in ((s0, smid), (smid, s1)):
                pending.append((left, right, bottom, top, depth+1))
        splits += 1
    assert leaves == 3*splits + 1
    print("certified boxes", leaves, "splits", splits, "maximum depth", max_depth)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    resource.setrlimit(resource.RLIMIT_CPU, (120,120))
    lower_witness()
    certify_upper()
    print(FLOOR, "<", TARGET_DENOMINATOR, "* M_2 <", CEILING)
