"""Points and lines of P^2, and the function phi of Lemma 7.2.

Points and lines are primitive 3-vectors up to scalar: integer vectors with positive first nonzero entry (over Q), or
vectors with first nonzero entry 1 (over F_p).  The working field is Q unless `modulus(p)` is active.

For a finite multiset P of points spanning P^2 that contains the frame e1, e2, e3, u = (1,1,1),
    phi(P)(s) = chi{x in the torus : beta(P + x) = s}
is computed from the arrangement A(P) of lines through two distinct points of P and the coordinate lines, using
Lemma 7.2 (beta(P + x) = beta(P) + l_P(x) - 2 for x outside P, beta unchanged for x in P) and additivity of chi.
"""
from contextlib import contextmanager
from fractions import Fraction
from functools import reduce
from itertools import combinations
from math import gcd

_MOD = None   # None: exact over Q; a prime p: over F_p


@contextmanager
def modulus(p):
    """Work over F_p inside the block (used for points defined over number fields, reduced at a split prime)."""
    global _MOD
    old, _MOD = _MOD, p
    try:
        yield
    finally:
        _MOD = old


def current_modulus():
    return _MOD


def red(x):
    return x % _MOD if _MOD is not None else x


def prim(v):
    if _MOD is not None:
        v = tuple(x % _MOD for x in v)
        for x in v:
            if x:
                inv = pow(x, _MOD - 2, _MOD)
                return tuple(y * inv % _MOD for y in v)
        return (0, 0, 0)
    g = reduce(gcd, v)
    if g == 0:
        return (0, 0, 0)
    v = tuple(x // g for x in v)
    first = next(x for x in v if x)
    return v if first > 0 else tuple(-x for x in v)


def cross(a, b):
    return prim((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


def dot(a, b):
    return red(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def det3(a, b, c):
    return red(a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
               + a[2] * (b[0] * c[1] - b[1] * c[0]))


E = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
U = (1, 1, 1)
COORD = [cross(E[1], E[2]), cross(E[0], E[2]), cross(E[0], E[1])]   # x = 0, y = 0, z = 0


def in_torus(p):
    return all(red(c) != 0 for c in p)


def from_affine(y, z):
    """The point (1, y, z) for rationals y, z (over Q), or residues y, z (over F_p)."""
    if _MOD is not None:
        return prim((1, y, z))
    y, z = Fraction(y), Fraction(z)
    d = y.denominator * z.denominator // gcd(y.denominator, z.denominator)
    return prim((d, int(y * d), int(z * d)))


def rank(vs):
    vs = [v for v in vs if any(red(c) for c in v)]
    if not vs:
        return 0
    for a, b in combinations(vs, 2):
        if cross(a, b) != (0, 0, 0):
            return 3 if any(det3(a, b, c) for c in vs) else 2
    return 1


def beta_crapo(pts):
    """Crapo's definition (-1)^r sum_S (-1)^|S| rk S; exponential, used only to test the faster formulas."""
    r = rank(pts)
    return (-1) ** r * sum((-1) ** k * rank(list(S)) for k in range(len(pts) + 1) for S in combinations(pts, k))


def beta_rank3(pts):
    """beta of a loopless rank-3 point multiset: simplify (parallel-element rule), then equation (7)."""
    D = sorted(set(prim(p) for p in pts))
    lines = {}
    for a, b in combinations(D, 2):
        lines.setdefault(cross(a, b), set()).update((a, b))
    n = len(D)
    return (n - 2) * (n - 3) // 2 - sum((len(s) - 1) * (len(s) - 2) // 2 for s in lines.values())


def arrangement(D):
    """A(D): lines through two distinct points of D -> set of points of D on the line."""
    lines = {}
    for a, b in combinations(D, 2):
        L = cross(a, b)
        if L not in lines:
            lines[L] = {p for p in D if dot(p, L) == 0}
    return lines


def phi(pts):
    """dict s -> chi{x in the torus : beta(pts + x) = s} (Lemma 7.2 and additivity)."""
    pts = [prim(p) for p in pts]
    D = sorted(set(pts))
    b0 = beta_rank3(pts)
    lines = arrangement(D)
    Ls = list(lines)
    verts = set(D) | {cross(a, b) for a, b in combinations(Ls, 2)}
    tverts = [p for p in verts if in_torus(p)]
    base = b0 + len(D) - 2           # beta(P + x) for x on no line of A(P): l_P(x) = |D|
    out = {}

    def add(s, c):
        if c:
            out[s] = out.get(s, 0) + c

    for p in tverts:                 # intersection points in the torus
        add(b0 if p in D else base - sum(len(lines[L]) - 1 for L in Ls if dot(p, L) == 0), 1)
    chi_lines = 0
    for L in Ls:                     # open parts of the lines in the torus
        if L in COORD:
            continue
        chiL = 2 - len({cross(L, C) for C in COORD}) - sum(1 for p in tverts if dot(p, L) == 0)
        add(base - (len(lines[L]) - 1), chiL)
        chi_lines += chiL
    add(base, -chi_lines - len(tverts))   # complement; chi(torus) = 0
    return dict(sorted(out.items()))
