"""Proposition 7.4: W_{3,4}(s) = sum over the strata sigma of the torus of v of chi(sigma) F_sigma(s).

Strata: the open part of each of the 53 curves (chi = 2 minus the number of parameter values of a birational
parametrization by P^1 mapping to the coordinate lines, the line at infinity, or another curve), the 738 intersection
points (by Galois orbit), and the complement (chi = 0 minus the rest, since chi(torus) = 0).  F is evaluated exactly
at a rational point of each open curve piece (two points, required to agree) and of the complement; at a rational
intersection point exactly; at an irrational one at its reduction modulo a split prime p at which the set of curves
through it is the same as over Q[Y]/(r) (a stronger check, of the full incidence pattern of the 25 line vectors, is in
checks.py).
"""
import functools
import random
from fractions import Fraction

import flint
import sympy as sp

from . import fibre, plane

w, y, z, t0, t1, s = sp.symbols("w y z t0 t1 s")
x = sp.symbols("x")   # flint prints polynomials in x


def _homog(f):
    d = sp.Poly(f, y, z).total_degree()
    return sp.expand(w**d * f.subs({y: y / w, z: z / w})), d


def _n_roots_P1(G):
    """number of distinct roots in P^1 of a binary form G(t0, t1)."""
    G = sp.Poly(sp.expand(G), t0, t1)
    g = sp.Poly(G.as_expr().subs(t0, 1), t1)
    finite = sp.sqf_part(g).degree() if g.degree() > 0 else 0
    return finite + (1 if g.degree() < G.total_degree() else 0)


def parametrize(f):
    """A parametrization P^1 -> curve f = 0 (homogeneous in t0, t1), bijective off the singular points:
    lines by two points; conics by projection from a rational point; cubics from a rational double point."""
    Fh, d = _homog(f)
    if d == 1:
        A, B = sp.Matrix([[sp.diff(Fh, v) for v in (w, y, z)]]).nullspace()
        A, B = A * sp.lcm([sp.denom(e) for e in A]), B * sp.lcm([sp.denom(e) for e in B])
        return [sp.expand(t0 * A[i] + t1 * B[i]) for i in range(3)]
    grads = [sp.diff(Fh, v) for v in (w, y, z)]
    rng = range(-4, 5)
    cands = []
    for P in [(1, a, b) for a in rng for b in rng] + [(0, 1, b) for b in rng] + [(0, 0, 1)]:
        sub = dict(zip((w, y, z), P))
        if Fh.subs(sub) == 0 and (d == 2 or all(g.subs(sub) == 0 for g in grads)):
            cands.append(P)
    if not cands:
        raise RuntimeError(f"no rational base point found for {f}")
    P = sp.Matrix(cands[0])
    basis = [sp.Matrix(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    Q0, Q1 = [b for b in basis if sp.Matrix.hstack(P, b).rank() == 2][:2]
    if sp.Matrix.hstack(P, Q0, Q1).rank() < 3:
        Q1 = next(b for b in basis if sp.Matrix.hstack(P, Q0, b).rank() == 3)
    Qt = t0 * Q0 + t1 * Q1
    ex = sp.Poly(sp.expand(Fh.subs(dict(zip((w, y, z), list(P + s * Qt))))), s)
    co = {k[0]: c for k, c in zip(ex.monoms(), ex.coeffs())}
    assert min(co) == d - 1, (f, co)     # P has multiplicity d - 1 on the curve
    img = [sp.expand(co.get(d, 0) * P[i] - co[d - 1] * Qt[i]) for i in range(3)]
    g = sp.gcd_list(img)
    img = [sp.cancel(e / g) for e in img]
    assert sp.expand(Fh.subs(dict(zip((w, y, z), img)))) == 0
    return img


def F_exact(yv, zv):
    return fibre.F(plane.from_affine(Fraction(yv), Fraction(zv)))


def _eval_mod(P, a, b, p):
    return sum(int(sp.numer(c)) * pow(int(sp.denom(c)), -1, p) * pow(a, i, p) * pow(b, j, p)
               for (i, j), c in zip(P.monoms(), P.coeffs())) % p


def reduce_orbit(o, C, curve_polys, p_start=1000000007, need_all_roots=False):
    """Yield (p, [(y, z) mod p, ...]) for split primes p at which the curves through the point are as over Q[Y]/(r)."""
    hp = sp.Poly(sp.sympify(o["h"].replace("^", "**")), x)
    p = p_start
    while True:
        roots = [int(-rt[0]) % p for rt, _ in flint.nmod_poly(o["r"], p).factor()[1] if rt.degree() == 1]
        ok_den = all(int(sp.denom(c)) % p for c in hp.coeffs())
        if roots and ok_den and (not need_all_roots or len(roots) == o["deg"]):
            pts = []
            for th in roots:
                zz = sum(int(sp.numer(c)) * pow(int(sp.denom(c)), -1, p) * pow(th, k, p)
                         for (k,), c in zip(hp.monoms(), hp.coeffs())) % p
                yy = (th - C * zz) % p
                if [j for j, P in enumerate(curve_polys) if _eval_mod(P, yy, zz, p) == 0] == list(o["Z"]):
                    pts.append((yy, zz))
            if pts:
                yield p, pts
        p = int(sp.nextprime(p + 1000))


def F_orbit(o, C, curve_polys):
    if o["deg"] == 1:
        Yv = sp.Rational(-o["r"][0], o["r"][1])
        zz = sp.sympify(o["h"].replace("^", "**")).subs(x, Yv)
        return F_exact(Yv - C * zz, zz)
    p, pts = next(reduce_orbit(o, C, curve_polys))
    with plane.modulus(p):
        return fibre.F((1, *pts[0]), random.Random(1))


def compute(orb, log=print):
    C = orb["C"]
    curves = [sp.sympify(c) for c in orb["curves"]]
    curve_polys = [sp.Poly(c, y, z) for c in curves]
    orbits = orb["orbits"]
    strata = []    # (kind, description, chi, F)
    for ci, f in enumerate(curves):
        img = parametrize(f)
        others = [sp.Poly(sp.expand(_homog(g)[0].subs(dict(zip((w, y, z), img)))), t0, t1)
                  for j, g in enumerate(curves) if j != ci]
        plist = [sp.Poly(img[0] * img[1] * img[2], t0, t1)] + others
        assert all(not q.is_zero for q in plist)
        G = functools.reduce(lambda a, b: a.lcm(b), plist).as_expr()
        chi = 2 - _n_roots_P1(G)
        rng = random.Random(ci)
        Fs = []
        while len(Fs) < 2:
            a, b = rng.randint(-50, 50), rng.randint(1, 50)
            if sp.expand(G.subs({t0: b, t1: a})) == 0:
                continue
            pt = [e.subs({t0: b, t1: a}) for e in img]
            Fs.append(F_exact(pt[1] / pt[0], pt[2] / pt[0]))
        assert Fs[0] == Fs[1], f"F not constant on the open part of {f}"
        strata.append({"kind": "curve", "what": str(f), "deg": sp.Poly(f, y, z).total_degree(), "chi": chi, "F": Fs[0]})
    log(f"  w34: {len(curves)} curve pieces done")
    for o in orbits:
        strata.append({"kind": "point", "what": f"orbit of degree {o['deg']}", "deg": o["deg"], "chi": o["deg"],
                       "F": F_orbit(o, C, curve_polys), "Z": o["Z"]})
    log(f"  w34: {len(orbits)} point orbits done")
    rng = random.Random(99)
    while True:
        a = Fraction(rng.randint(-99, 99), rng.randint(1, 99))
        b = Fraction(rng.randint(-99, 99), rng.randint(1, 99))
        if a and b and all(g.subs({y: a, z: b}) != 0 for g in curves):
            break
    chi_open = -sum(st["chi"] for st in strata)
    strata.append({"kind": "open", "what": "complement", "deg": 0, "chi": chi_open, "F": F_exact(a, b)})
    W = {}
    for st in strata:
        for k, v in st["F"].items():
            W[k] = W.get(k, 0) + st["chi"] * v
    return {"strata": strata, "W": {k: v for k, v in sorted(W.items()) if v}}


def level_sets(strata):
    """Group the strata by the value of F (Table 4): list of (chi, F), largest top value first."""
    groups = {}
    for st in strata:
        key = tuple(sorted(st["F"].items()))
        groups[key] = groups.get(key, 0) + st["chi"]
    return sorted(((chi, dict(k)) for k, chi in groups.items() if chi), key=lambda g: (-max(g[1]), -g[0]))
