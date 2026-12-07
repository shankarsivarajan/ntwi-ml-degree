"""Galois orbits of the intersection points of the 53 curves in the torus of v, exactly.

An orbit is (r, h): r irreducible in Q[Y], with Y = y + C z for a fixed shear C, and z = h(Y) mod r.  For every pair of
curves we factor the resultant in z of the sheared equations, and over each factor r compute the common root in z by
gcds over the field Q[Y]/(r); the shear must separate the points (checked: the gcd must be linear).  Each orbit records
the set Z of curves through it.  The result does not depend on the shear (checked for C = 7 and C = 13).
"""
from itertools import combinations

import flint
import sympy as sp

QP = flint.fmpq_poly
y, z, Ys = sp.symbols("y z Y")


class _Field:
    """Q[Y]/(r)."""
    def __init__(self, r):
        self.r = r

    def red(self, a):
        return a % self.r

    def inv(self, a):
        g, u, _ = a.xgcd(self.r)
        assert g.degree() == 0 and g != 0
        return self.red(u / g)


def _trim(K, f):
    f = [K.red(c) for c in f]
    while f and f[-1] == 0:
        f.pop()
    return f


def _divmod(K, a, b):
    a = a[:]
    q = [QP([])] * max(len(a) - len(b) + 1, 1)
    lb = K.inv(b[-1])
    while len(a) >= len(b) and a:
        c = K.red(a[-1] * lb)
        shift = len(a) - len(b)
        q[shift] = c
        for i, bc in enumerate(b):
            a[i + shift] = K.red(a[i + shift] - c * bc)
        a = _trim(K, a)
    return _trim(K, q), a


def _gcd(K, a, b):
    a, b = _trim(K, a), _trim(K, b)
    while b:
        a, b = b, _divmod(K, a, b)[1]
    return a


def _eval_z(K, f, h):
    acc = QP([])
    for c in reversed(f):
        acc = K.red(acc * h + c)
    return acc


def curve_exprs(facs):
    return [sp.sympify(f.replace("^", "**")) for f in facs if f not in ("y", "z")]


def compute(facs, C=7):
    curves = curve_exprs(facs)
    sheared = [sp.Poly(sp.expand(f.subs(y, Ys - C * z)), z) for f in curves]
    def coeffs_in_z(P):
        return [QP([int(c) for c in sp.Poly(cc, Ys).all_coeffs()[::-1]]) if cc != 0 else QP([])
                for cc in P.all_coeffs()[::-1]]
    SH = [coeffs_in_z(P) for P in sheared]
    orbits = {}
    for i, j in combinations(range(len(curves)), 2):
        res = sp.Poly(sp.resultant(sheared[i].as_expr(), sheared[j].as_expr(), z), Ys)
        if res.is_zero:
            raise RuntimeError("two curves share a component")
        for r, _ in flint.fmpz_poly([int(c) for c in res.all_coeffs()[::-1]]).factor()[1]:
            if r.degree() == 0:
                continue
            K = _Field(QP(r))
            G = _trim(K, _gcd(K, SH[i], SH[j]))
            if len(G) <= 1:
                continue                              # common root only at infinity
            if len(G) > 2:
                dG = _trim(K, [c * (k + 1) for k, c in enumerate(G[1:])])
                G = _divmod(K, G, _gcd(K, G, dG))[0]
            if len(G) > 2:
                raise RuntimeError(f"shear {C} does not separate the points over r = {r}")
            h = K.red(-G[0] * K.inv(G[1]))
            if h == 0 or K.red(QP([0, 1]) - C * h) == 0:
                continue                              # z = 0 or y = 0: off the torus
            rq = QP(r)
            key = f"{rq / rq[rq.degree()]}|{h}"
            if key not in orbits:
                Zs = [k for k in range(len(curves)) if _eval_z(K, SH[k], h) == 0]
                orbits[key] = {"r": [int(c) for c in r], "h": str(h), "deg": r.degree(), "Z": Zs}
    return {"C": C, "curves": [str(c) for c in curves], "orbits": list(orbits.values())}
