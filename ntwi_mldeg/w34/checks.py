"""Checks of the steps of the proof of Proposition 7.4 that the assembly takes as given.

lemma62_vs_crapo     beta(P + x) from Lemma 7.2 / equation (7) agrees with Crapo's definition on random and special
                     configurations of e1, e2, e3, u and three or four further points.
curves_complete      every curve on which two of the 25 line vectors become proportional, or one vanishes (a content
                     factor), is among the 53 curves or is y = 0 or z = 0.
irrational_patterns  for each irrational orbit, the vanishing / proportionality / dependence pattern of the 25 vectors
                     over its residue field Q[Y]/(r) equals the pattern at the reduced point mod p, and F there
                     equals the value used in the assembly.
conjugates           F agrees at all Galois-conjugate points of each irrational orbit, at two split primes.
symmetry             beta(u, v, w, x) = beta(u, 1/v, w/v, x/v) pointwise, and F is invariant under the order-12 group.
"""
import random
from fractions import Fraction
from itertools import combinations

import flint
import sympy as sp

from . import assemble, fibre, plane

y, z, x = sp.symbols("y z x")
QP = flint.fmpq_poly


def lemma62_vs_crapo(n=400, seed=5):
    rng = random.Random(seed)
    small = [Fraction(a, b) for a in (-3, -2, -1, 1, 2, 3) for b in (1, 2)]
    bad = 0
    for _ in range(n):
        cols = [plane.from_affine(rng.choice(small), rng.choice(small)) for _ in range(rng.choice((3, 4)))]
        pts = plane.E + [plane.U] + cols
        bad += plane.beta_rank3(pts) != plane.beta_crapo(pts)
    return bad, n


def _fac_strings(expr):
    out = set()
    for f, _ in sp.factor_list(expr)[1]:
        P = sp.Poly(f, y, z)
        P = P if P.LC() > 0 else -P
        out.add(str(P.as_expr()).replace("**", "^"))
    return out


def curves_complete(vp):
    W = [[sp.sympify(e.replace("^", "**")) for e in v] for v in vp["W"]]
    facs = set(vp["facs"])
    missing = set()
    for i, j in combinations(range(len(W)), 2):
        nz = [sp.expand(e) for e in sp.Matrix(W[i]).cross(sp.Matrix(W[j])) if sp.expand(e) != 0]
        missing |= _fac_strings(sp.gcd_list(nz)) - facs
    for h in vp["H"]:
        if sp.sympify(h).free_symbols:
            missing |= _fac_strings(sp.sympify(h)) - facs
    return missing


def cubic_singularities_in_curves(orb):
    """Verify every singular point of a cubic in the torus lies on at least one other curve."""
    curves = [sp.sympify(c) for c in orb["curves"]]
    for f in curves:
        if sp.Poly(f, y, z).total_degree() == 3:
            for pt in sp.solve([f, sp.diff(f, y), sp.diff(f, z)], [y, z], dict=True):
                if pt[y] != 0 and pt[z] != 0 and sum(c.subs(pt) == 0 for c in curves) < 2:
                    return False
    return True


def _pattern(vals, iszero, mul, sub, add):
    def cr(a, b):
        return (sub(mul(a[1], b[2]), mul(a[2], b[1])), sub(mul(a[2], b[0]), mul(a[0], b[2])),
                sub(mul(a[0], b[1]), mul(a[1], b[0])))
    zero = tuple(all(iszero(c) for c in v) for v in vals)
    crs = {(i, j): cr(vals[i], vals[j]) for i, j in combinations(range(len(vals)), 2)}
    prop = tuple(all(iszero(t) for t in crs[k]) for k in sorted(crs))
    dep = tuple(iszero(add(add(mul(vals[i][0], crs[(j, k)][0]), mul(vals[i][1], crs[(j, k)][1])),
                           mul(vals[i][2], crs[(j, k)][2])))
                for i, j, k in combinations(range(len(vals)), 3))
    return zero, prop, dep


def irrational_patterns(vp, orb, result):
    C = orb["C"]
    Wp = [[sp.Poly(sp.sympify(e.replace("^", "**")), y, z) for e in v] for v in vp["W"]]
    curve_polys = [sp.Poly(sp.sympify(c), y, z) for c in orb["curves"]]
    Fstored = [st["F"] for st in result["strata"] if st["kind"] == "point"]
    n = n_bad_pattern = n_bad_F = 0
    for o, Fo in zip(orb["orbits"], Fstored):
        if o["deg"] == 1:
            continue
        r = QP(o["r"])
        def K(a, r=r):
            return a % r
        hp = sp.Poly(sp.sympify(o["h"].replace("^", "**")), x)
        h = QP([0])
        for (k,), c in zip(hp.monoms(), hp.coeffs()):
            h += QP([0] * k + [1]) * flint.fmpq(int(sp.numer(c)), int(sp.denom(c)))
        yK, zK = K(QP([0, 1]) - C * h), h
        def evK(P):
            acc = QP([])
            for (a, b), c in zip(P.monoms(), P.coeffs()):
                acc = K(acc + flint.fmpq(int(sp.numer(c)), int(sp.denom(c))) * K(yK ** a) * K(zK ** b))
            return acc
        patK = _pattern([[evK(P) for P in v] for v in Wp], lambda a: a == 0, lambda a, b: K(a * b),
                        lambda a, b: a - b, lambda a, b: a + b)
        for p, pts in assemble.reduce_orbit(o, C, curve_polys, p_start=3000000019):
            yy, zz = pts[0]
            patp = _pattern([[assemble._eval_mod(P, yy, zz, p) for P in v] for v in Wp], lambda a: a % p == 0,
                            lambda a, b: a * b % p, lambda a, b: (a - b) % p, lambda a, b: (a + b) % p)
            if patp == patK:
                break
            n_bad_pattern += 1
        with plane.modulus(p):
            n_bad_F += fibre.F((1, yy, zz), random.Random(11)) != Fo
        n += 1
    return n, n_bad_pattern, n_bad_F


def conjugates(orb, result, primes_per_orbit=2):
    C = orb["C"]
    curve_polys = [sp.Poly(sp.sympify(c), y, z) for c in orb["curves"]]
    Fstored = [st["F"] for st in result["strata"] if st["kind"] == "point"]
    n = bad = 0
    for o, Fo in zip(orb["orbits"], Fstored):
        if o["deg"] < 2:
            continue
        gen = assemble.reduce_orbit(o, C, curve_polys, p_start=2000000011, need_all_roots=True)
        for _ in range(primes_per_orbit):
            p, pts = next(gen)
            for yy, zz in pts:
                with plane.modulus(p):
                    bad += fibre.F((1, yy, zz), random.Random(3)) != Fo
                n += 1
    return n, bad


def symmetry(n=3000, seed=1):
    rng = random.Random(seed)
    def rv():
        return (Fraction(rng.choice([-3, -2, -1, 1, 2, 3])),
                Fraction(rng.choice([-3, -2, -1, 1, 2, 3]), rng.choice([1, 2])))
    E, fa = plane.E, plane.from_affine
    bad = 0
    for _ in range(n):
        v, w_, x_ = rv(), rv(), rv()
        b1 = plane.beta_rank3(E + [plane.U, fa(*v), fa(*w_), fa(*x_)])
        b2 = plane.beta_rank3(E + [plane.U, fa(1 / v[0], 1 / v[1]), fa(w_[0] / v[0], w_[1] / v[1]), fa(x_[0] / v[0], x_[1] / v[1])])
        bad += b1 != b2
    G = [lambda a, b: (1 / a, 1 / b), lambda a, b: (b, a), lambda a, b: (1 / a, b / a), lambda a, b: (a / b, 1 / b),
         lambda a, b: (b / a, 1 / a), lambda a, b: (1 / b, a / b)]
    tests = [(3, 11), (2, -1), (Fraction(1, 2), Fraction(1, 4)), (3, 9), (-1, -1), (5, 5), (2, Fraction(3, 2))]
    F = assemble.F_exact
    inv_ok = all(all(F(*g(Fraction(a), Fraction(b))) == F(Fraction(a), Fraction(b)) for g in G) for a, b in tests)
    return bad, n, inv_ok
