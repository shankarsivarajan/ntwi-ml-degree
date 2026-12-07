"""Appendix A.3: the Euler characteristics of the base cases from point counts over finite fields.

The counts #X(M)(F_p) come from fpcount.py, which uses only the lines of M (stored in data/counts_bases3.json; p <= 500,
p <= ~400 for the three-parameter cases).  chi is read off as follows; none of this is a proof (finitely many primes),
and none of it uses the exact solvers.

- quasi-polynomial counts: for the least N such that every residue class mod N is fitted by a polynomial of degree
  <= 3 (verified on spare primes), chi = P_1(1), the class p = 1 mod N (Katz);
- finite sets over non-abelian fields (DIM0): chi = the maximal count;
- genus-0 curves (GENUS0): N_q = q - B(Frob), chi = 1 - max B, using also counts over F_{p^r} (data/counts_bases3_ext.json);
- genus-1 curves (GENUS1): N_p = p - a_p - B(Frob_p), a_p from the Legendre sums of w^2 = D(u), D the discriminant of
  the curve equation in the variable of degree 2; chi = -1 - max B;
- a surface with an Artin part (ARTIN): N_q = q^2 + c1 q + R(Frob), chi = 1 + c1 + max R, using counts over F_{p^2};
- surfaces with a CM weight-3 part (CM, with D): N_p = p^2 + c1 p + c0(Frob) + b_p, b_p = 0 at primes inert in
  Q(sqrt(-D)) and +-(a^2 - D b^2)/2 with 4p = a^2 + D b^2 otherwise; chi = 1 + c1 + max c0 + 2.

The equation-based counts over F_{p^r} use the parametrization of param.realize; their F_p values are first checked
against the brute-force counts.
"""
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
import multiprocessing
from pathlib import Path

import flint
import sympy as sp

from . import fpcount, param
from .bases import DATA, SMALL, ten

DIM0 = [3, 10, 30, 32, 34, 35, 36, 63, 84, 89, 91]
GENUS0 = [59, 60, 61, 62, 79, 80, 83, 88, 95, 96]
GENUS1 = [4, 27, 29, 43, 54, 55, 64, 67, 85, 87, 90]
ARTIN = [145]
CM = {78: 11, 86: 7, 100: 8, 141: 7}
MODS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 16, 20, 24, 30, 40, 60, 120]


# ---- quasi-polynomial fit -----------------------------------------------------------------------------------------
def _interp(pts):
    k = len(pts)
    coef = [Fraction(0)] * k
    for i, (xi, yi) in enumerate(pts):
        basis, den = [Fraction(1)], Fraction(1)
        for j, (xj, _) in enumerate(pts):
            if j != i:
                basis = [Fraction(0)] + basis
                for t in range(len(basis) - 1):
                    basis[t] -= xj * basis[t + 1]
                den *= xi - xj
        for t in range(k):
            coef[t] += yi * basis[t] / den
    return coef


def _ev(coef, x):
    return sum(c * x ** i for i, c in enumerate(coef))


def fit(cnt, D=3, pmin=11, extra=2):
    """(N, polynomials by class, chi = P_1(1), spare primes in class 1), or None if no modulus fits."""
    ps = sorted(p for p in cnt if p >= pmin)
    for N in MODS:
        classes = defaultdict(list)
        for p in ps:
            classes[p % N].append(p)
        if N > 1 and len(classes) < sum(1 for r in range(N) if math.gcd(r, N) == 1):
            continue
        good, polys = True, {}
        for r, cps in classes.items():
            if len(cps) < D + 1 + (extra if r == 1 % N else 1):
                good = False
                break
            coef = _interp([(p, cnt[p]) for p in cps[-(D + 1):]])
            if any(_ev(coef, p) != cnt[p] for p in cps):
                good = False
                break
            polys[r] = coef
        if good:
            return N, polys, _ev(polys[1 % N], 1), len(classes[1 % N]) - (D + 1)
    return None


# ---- counts from the equations of the parametrization, over F_{p^r} ------------------------------------------------
def model(n, lines):
    params, eqs, ineqs, F, order = param.realize(n, lines)
    G = list(sp.groebner(eqs, *params, order="grevlex").exprs)
    facs = []
    for g in ineqs:
        for f, _ in sp.factor_list(g)[1]:
            if not f.is_number and f not in facs:
                facs.append(f)
    return params, G, facs


def count_eq(p, r, params, G, facs):
    """#{points in F_q^k, q = p^r : all G = 0, all facs != 0}, solving in the variable of lowest degree in G."""
    z = min(params, key=lambda v: max(sp.degree(g, v) for g in G))
    xs = [v for v in params if v != z]
    ctx = flint.fq_default_ctx(p, r)
    R = flint.fq_default_poly_ctx(ctx)
    gen = ctx.gen()
    elems = []
    for digits in itertools.product(range(p), repeat=r):
        v = ctx(0)
        for k, d in enumerate(digits):
            if d:
                v += d * gen ** k
        elems.append(v)

    def terms(e):
        P = sp.Poly(e, *xs, z)
        return [(m[:-1], m[-1], int(c)) for m, c in P.terms()]
    Gt, Ft = [terms(g) for g in G], [terms(f) for f in facs]
    zmax = max(m[1] for t in Gt + Ft for m in t)
    emax = max([e for t in Gt + Ft for mon, _, _ in t for e in mon] + [0])
    q = p ** r
    total = 0
    for pt in itertools.product(elems, repeat=len(xs)):
        pw = [[a ** i for i in range(emax + 1)] for a in pt]

        def zp(t):
            cs = [ctx(0)] * (zmax + 1)
            for mon, k, c in t:
                v = ctx(c)
                for a, e in zip(pw, mon):
                    v *= a[e]
                cs[k] += v
            return R(cs)
        fs = [zp(t) for t in Ft]
        if any(f.is_zero() for f in fs):
            continue
        g = zp(Gt[0])
        for t in Gt[1:]:
            g = g.gcd(zp(t))
        if g.is_zero():
            fp_ = R([1])
            for f in fs:
                fp_ *= f
            total += q - (len(fp_.roots()) if fp_.degree() > 0 else 0)
            continue
        if g.degree() <= 0:
            continue
        total += sum(1 for y0, _ in g.roots() if all(not f(y0).is_zero() for f in fs))
    return total


# ---- genus one: a_p by Legendre sums -------------------------------------------------------------------------------
def genus_one_D(n, lines):
    (x, y), G, facs = model(n, lines)
    for f, _ in sp.factor_list(G[0])[1]:
        for u, v in ((x, y), (y, x)):
            if sp.degree(f, v) == 2:
                a, b, c = [sp.expand(t) for t in sp.Poly(f, v).all_coeffs()]
                cont, fl = sp.factor_list(sp.expand(b * b - 4 * a * c))
                D = sp.Integer(cont)
                for h, e in fl:
                    if e % 2:
                        D *= h
                D = sp.Poly(sp.expand(D), u)
                if D.degree() in (3, 4):
                    return D
    return None


def _legendre(a, p):
    a %= p
    return 0 if a == 0 else (1 if pow(a, (p - 1) // 2, p) == 1 else -1)


def ap(D, p):
    cs = [int(c) for c in D.all_coeffs()]
    Dp = sp.Poly([c % p for c in cs], D.gen, modulus=p)
    if Dp.degree() != D.degree() or sp.degree(sp.gcd(Dp, Dp.diff())) > 0:
        return None
    s = 0
    for t in range(p):
        v = 0
        for c in cs:
            v = (v * t + c) % p
        s += 1 + _legendre(v, p)
    s += 1 if D.degree() == 3 else 1 + _legendre(cs[0], p)
    return p + 1 - s


# ---- CM weight-3 part -----------------------------------------------------------------------------------------------
def _bvals(p, D):
    out = set()
    a = 0
    while a * a <= 4 * p:
        r = 4 * p - a * a
        if r % D == 0:
            b2 = r // D
            b = math.isqrt(b2)
            if b * b == b2 and b > 0 and (a * a - D * b2) % 2 == 0:
                out |= {(a * a - D * b2) // 2, -(a * a - D * b2) // 2}
        a += 1
    return out


def _c1(cnt):
    return Counter(round((N - p * p) / p) for p, N in cnt.items() if p >= 100).most_common(1)[0][0]


# ---- the analyses ---------------------------------------------------------------------------------------------------
def chi_from_counts(name, n, lines, cnt, ext):
    """(chi, description) from the point counts."""
    if name.startswith("B10_"):
        i = int(name[4:])
        if i in DIM0:
            return max(cnt.values()), "finite set: maximal count"
        if i in GENUS0:
            B = [p - N for p, N in cnt.items() if p >= 11] + [p ** r - N for p, r, N in ext]
            return 1 - max(B), "genus-0 curve: 1 - max(q - N_q)"
        if i in GENUS1:
            D = genus_one_D(n, lines)
            B = [p - a - cnt[p] for p in cnt if p >= 11 and (a := ap(D, p)) is not None]
            return -1 - max(B), f"genus-1 curve: w^2 = {D.as_expr()}, -1 - max(p - a_p - N_p)"
        if i in ARTIN:
            c1 = _c1(cnt)
            Rv = [N - p * p - c1 * p for p, N in cnt.items() if p >= 11]
            Rv += [N - (p ** r) ** 2 - c1 * p ** r for p, r, N in ext]
            return 1 + c1 + max(Rv), f"surface, N = q^2 {c1:+d} q + R: 1 {c1:+d} + max R"
        if i in CM:
            D, c1 = CM[i], _c1(cnt)
            inert = [p for p in cnt if p >= 30 and _legendre(-D, p) == -1]
            c0s = {cnt[p] - p * p - c1 * p for p in inert}
            for p in cnt:
                if p >= 30 and _legendre(-D, p) == 1:
                    d = cnt[p] - p * p - c1 * p
                    if not any(d - c0 in _bvals(p, D) for c0 in c0s):
                        return None, f"CM D={D}: prime {p} unexplained"
            return 1 + c1 + max(c0s) + 2, f"CM surface, Q(sqrt(-{D if D != 8 else 2})): 1 {c1:+d} + max c0 + 2"
    r = fit(cnt)
    if r is None:
        return None, "no quasi-polynomial fit"
    N, polys, chi, spare = r
    return int(chi), f"quasi-polynomial, modulus {N}, {spare} spare primes"


def all_bases():
    """(name, n, lines, exact chi) for the 12 + 151 base cases."""
    out = [(name, n, lines, v) for name, n, lines, v in SMALL]
    out += [(f"B10_{i}", b["n"], b["lines"], b["chi"]) for i, b in enumerate(ten())]
    return out


def _small_key(name):
    return {"Moebius-Kantor": "MK", "Hesse minus a line": "B9_6", "Hesse": "B9_7", "Pappus": "B9_9"}.get(name, name)


def recount(pmax=500, pmax3=400, procs=30, log=print):
    """Recount every base case over F_p (brute force); returns the dict stored in data/counts_bases3.json."""
    jobs = []
    for name, n, lines, _ in all_bases():
        params = len(param.realize(n, lines)[0]) if name.startswith("B10_") else 0
        jobs.append((_small_key(name), n, lines, pmax3 if params >= 3 else pmax))
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        res = pool.starmap(_count_one, jobs)
    out = {k: v for k, v in res}
    log(f"recounted {len(out)} base cases")
    return out


def _count_one(key, n, lines, pmax):
    ps = [p for p in fpcount.primes(7, pmax)]
    return key, {str(p): c for p, c in fpcount.run(n, lines, ps).items()}


def recount_ext(log=print):
    """Counts over F_{p^r} for the cases that need them (data/counts_bases3_ext.json)."""
    B = ten()
    plan = {61: [(p, r) for p in (11, 13) for r in (1, 2, 3, 4)] + [(p, r) for p in (17, 19, 23, 29, 31) for r in (1, 2, 3)],
            145: [(11, 2), (13, 2), (17, 2), (19, 2), (23, 2), (11, 3)]}
    out = {}
    for i, pr in plan.items():
        params, G, facs = model(B[i]["n"], B[i]["lines"])
        out[f"B10_{i}"] = [[p, r, count_eq(p, r, params, G, facs)] for p, r in pr]
        log(f"B10_{i}: {len(pr)} counts over extension fields")
    return out


def run(check, log=print, recount_all=False, procs=30):
    cnts = recount(procs=procs, log=log) if recount_all else json.load(open(DATA / "counts_bases3.json"))
    ext = recount_ext(log=log) if recount_all else json.load(open(DATA / "counts_bases3_ext.json"))
    if recount_all:
        stored = json.load(open(DATA / "counts_bases3.json"))
        check("App. A.3: recounted F_p counts equal data/counts_bases3.json",
              all({p: c for p, c in cnts[k].items() if p in stored[k]} == stored[k] for k in stored))
    # the equation-based counts agree with the brute-force counts over F_p (curves and the surfaces checked)
    B = ten()
    bad = []
    for i in GENUS0[:2] + GENUS1[:2] + ARTIN:
        params, G, facs = model(B[i]["n"], B[i]["lines"])
        for p in (11, 13, 17):
            if count_eq(p, 1, params, G, facs) != cnts[f"B10_{i}"][str(p)]:
                bad.append((i, p))
    check("App. A.3: counts from the parametrization equal the brute-force counts over F_p (sample)", not bad, str(bad))
    kinds = Counter()
    wrong = []
    for name, n, lines, exact in all_bases():
        key = _small_key(name)
        cnt = {int(p): c for p, c in cnts[key].items()}
        chi, how = chi_from_counts(name, n, lines, cnt, ext.get(key, []))
        kinds[how.split(":")[0].split(",")[0]] += 1
        if chi != exact:
            wrong.append((name, chi, exact, how))
    log(f"App. A.3 methods: {dict(kinds)}")
    check("App. A.3: chi from point counts equals the exact chi for all 12 + 151 base cases", not wrong, str(wrong[:5]))
    check("App. A.3: 12 + 114 base cases have quasi-polynomial counts",
          kinds["quasi-polynomial"] == 126, str(kinds["quasi-polynomial"]))
