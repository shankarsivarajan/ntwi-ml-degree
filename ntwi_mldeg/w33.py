"""Proposition 7.1: the weights W_{3,3}(s) = chi{A in T_{3,3} : beta(M_A) = s}, as in its proof.

A = [u | v | w] with u = (1, 1, 1), v = (1, x, y), w = (1, z, t).  We fibre over v: for fixed v, w -> beta(M_A) is
constant on the strata of the arrangement of the lines through two of e1, e2, e3, u, v, whose combinatorics depends
only on which of x - 1, y - 1, x - y vanish (the five types of v in pstrata).  The Euler characteristics of the open
strata of a line arrangement in P^2 are 1 for a point, 2 minus the number of intersection points for the open part of
a line, and 3 minus those of the lines and points for the complement; strata in a coordinate line are discarded.
All arithmetic is exact, over Q.
"""
import itertools
from fractions import Fraction as Fr
import sympy as sp

def rank(vecs):
    return sp.Matrix.hstack(*vecs).rank() if vecs else 0

def beta(vecs):
    n = len(vecs); r = rank(vecs)
    return (-1)**r * sum((-1)**len(S) * rank([vecs[i] for i in S])
                         for k in range(n+1) for S in itertools.combinations(range(n), k))

def V(*a): return sp.Matrix([sp.Rational(t) for t in a])

E = [V(1,0,0), V(0,1,0), V(0,0,1)]
U = V(1,1,1)

def normalize(n):
    for c in n:
        if c != 0: return tuple(t / c for t in n)

def fibre(p):
    """dict s -> chi{q in torus : beta(e1,e2,e3,u,p,q) = s} for fixed p."""
    pts = E + [U, p]
    lines = {}
    for a, b in itertools.combinations(pts, 2):
        n = a.cross(b)
        if any(n): lines[normalize(n)] = sp.Matrix(n)
    L = list(lines.values())
    coord = [i for i, n in enumerate(L) if sum(1 for c in n if c != 0) == 1]
    # lattice points: intersections of pairs
    P = {}
    for i, j in itertools.combinations(range(len(L)), 2):
        v = L[i].cross(L[j]); P.setdefault(normalize(v), sp.Matrix(v))
    P = list(P.values())
    on = lambda pt, ln: (ln.T * pt)[0] == 0
    strata = []  # (chi, representative point)
    for pt in P:
        strata.append((1, pt))
    for ln in L:
        k = sum(1 for pt in P if on(pt, ln))
        # representative: point on ln not on other lines
        b1, b2 = [sp.Matrix(v) for v in sp.Matrix([list(ln)]).nullspace()]
        for t in itertools.count(1):
            rep = b1 + sp.Rational(t, 7) * b2 * t
            if all(not on(rep, m) for m in L if normalize(m) != normalize(ln)): break
        strata.append((2 - k, rep))
    chi_plane = 3 - sum(c for c, r in strata[len(P):]) - len(P)
    for t in itertools.count(2):
        rep = V(1, t, t*t*t + 5)
        if all(not on(rep, m) for m in L): break
    strata.append((chi_plane, rep))
    out = {}
    for c, q in strata:
        if any(on(q, L[i]) for i in coord): continue   # not in torus
        s = beta(pts + [q])
        out[s] = out.get(s, 0) + c
    return out

# p strata: (chi of stratum, representative)
pstrata = [
    (2,  V(1, 2, 3)),    # generic: (C*)^2 minus lines x=1, y=1, x=y
    (-1, V(1, 1, 3)),    # x = 1, y != 1
    (-1, V(1, 3, 1)),    # y = 1, x != 1
    (-1, V(1, 3, 3)),    # x = y != 1
    (1,  V(1, 1, 1)),    # p = u
]


def weights33(verbose=False):
    """W_{3,3} by the fibration of Proposition 7.1, in exact arithmetic over Q."""
    W = {}
    for c, p in pstrata:
        f = fibre(p)
        if verbose:
            print('v =', list(p), 'chi', c, 'fibre', dict(sorted(f.items())))
        for s, val in f.items():
            W[s] = W.get(s, 0) + c * val
    return dict(sorted((s, val) for s, val in W.items() if val))


def verify(check, log=print):
    """Proposition 7.1, and the fibre functions Phi_v of its proof."""
    from .weights import weights
    phi = {}
    for c, p in pstrata:
        phi.setdefault(c if c != -1 else "S_i", fibre(p))
    check("Proposition 7.1: Phi_v = 13*6^K - 21*5^K + 6*4^K + 2*3^K off the three lines (chi 2), "
          "6*5^K - 8*4^K + 2*2^K on S_i (chi -1), and W_3,2 at v = u",
          phi[2] == {6: 13, 5: -21, 4: 6, 3: 2} and {s: w for s, w in phi["S_i"].items() if w} == {5: 6, 4: -8, 2: 2}
          and phi[1] == {3: 2, 2: -3, 1: 1}, str(phi))
    check("Proposition 7.1: W_3,3 = 1, -9, 6, 36, -60, 26", weights33() == weights(3, 3)[0])
