"""Appendix A.2: the weights W_{3,5}(s) from point counts over the finite fields F_q, q odd, q <= 31 or q = 37.

For each s, N_s(q) = P_s(q) + c_s rho(q), rho(q) = #roots of x^2 + x + 1 in F_q.  The ten fields of characteristic
at least 5 with q <= 31 determine P_s (degree <= 8) and c_s; the fields with 3, 9, 27, and 37 elements are checks.
W_{3,5}(s) = P_s(1) + 2 c_s (the branch q = 1 mod 3 at q = 1).

The counts are stored in data/counts_3x5.json; `recount` regenerates them (about 6 hours on 32 cores, dominated by
q = 37).  `mobius_kantor` enumerates the Mobius-Kantor strata of Appendix A.2 directly over small fields.
"""
import json
from pathlib import Path

import numba as nb
import numpy as np
import sympy as sp

from ..weights import DATA as WEIGHTS_DATA
from .fq import count, gf_tables

q = sp.symbols("q")
DATA = WEIGHTS_DATA / "counts_3x5.json"
FIT = [5, 7, 11, 13, 17, 19, 23, 25, 29, 31]
CHECK = [3, 9, 27, 37]

# Appendix A, Table 11, as printed
P35 = [sp.Integer(1), 45 * (q - 2), 30 * (q - 2) * (3 * q - 4), 30 * (q**3 + 6 * q**2 - 49 * q + 68),
       (q - 3) * (3 * q**3 + 217 * q**2 - 666 * q + 800), 5 * (q - 3) * (5 * q**3 + 89 * q**2 - 369 * q + 114),
       10 * (q - 3) * (13 * q**3 + 139 * q**2 - 1372 * q + 2372),
       30 * (49 * q**4 - 713 * q**3 + 3890 * q**2 - 9306 * q + 8194),
       2 * (118 * q**5 - 2425 * q**4 + 21950 * q**3 - 100625 * q**2 + 222282 * q - 186720),
       10 * (q**6 - 28 * q**5 + 611 * q**4 - 5696 * q**3 + 23382 * q**2 - 41172 * q + 23958),
       60 * (10 * q**5 - 93 * q**4 - 265 * q**3 + 5496 * q**2 - 19996 * q + 22592),
       5 * (q - 5) * (7 * q**5 + 444 * q**4 - 9700 * q**3 + 68193 * q**2 - 197430 * q + 201288),
       60 * (q - 5) * (9 * q**5 - 232 * q**4 + 2343 * q**3 - 11452 * q**2 + 26678 * q - 23526),
       40 * (q - 5) * (q**6 - 34 * q**5 + 476 * q**4 - 3485 * q**3 + 13914 * q**2 - 28296 * q + 22674),
       (q - 5) * (q**7 - 43 * q**6 + 788 * q**5 - 7937 * q**4 + 47097 * q**3 - 162834 * q**2 + 299280 * q - 222960)]
C35 = [0] * 7 + [-120, 1200, -5040, 11400, -15000, 11520, -4800, 840]
W35 = {1: 1, 2: -45, 3: 30, 4: 780, 5: -708, 6: 1610, 7: -23040, 8: 63180, 9: -88440, 10: 480, 11: 487440,
       12: -1286040, 13: 1506240, 14: -849600, 15: 188112}


def rho(x):
    return {0: 1, 1: 2, 2: 0}[x % 3]


def load(path=DATA):
    return {int(k): {int(s): c for s, c in v.items()} for k, v in json.loads(Path(path).read_text()).items()}


def recount(path, qs=FIT + CHECK, log=print, workdir=None):
    """Recompute the counts for the fields qs into the JSON file `path` (resumable)."""
    path = Path(path)
    workdir = Path(workdir or path.parent)
    data = json.loads(path.read_text()) if path.exists() else {}
    for x in sorted(qs):
        if str(x) in data:
            continue
        log(f"  counting 3x5 over F_{x}")
        data[str(x)] = {str(s): c for s, c in count(5, x, partial=workdir / f"partial_3x5_q{x}.json", log=log).items()}
        path.write_text(json.dumps(data, indent=1))
    return load(path)


def fit(counts):
    """P_s and c_s from the ten fields in FIT, exactly: N_s(q) = sum_k a_k q^k + R [q = 1 mod 3], c_s = R / 2."""
    A = sp.Matrix([[x**k for k in range(9)] + [1 if x % 3 == 1 else 0] for x in FIT])
    P, c = {}, {}
    for s in range(1, 16):
        sol = A.LUsolve(sp.Matrix([counts[x].get(s, 0) for x in FIT]))
        P[s] = sp.expand(sum(sol[k] * q**k for k in range(9)))
        c[s] = sol[9] / 2
    return P, c


# ---- the Mobius-Kantor strata (Appendix A.2) ------------------------------------------------------------------------
# points 0, 1, 2 = e1, e2, e3; 3 = u; 4..7 = the columns c2..c5.  A labeled matroid of Mobius-Kantor type: exactly
# seven three-point lines, no four-point line, and with the triple {e1, e2, e3} every point lies on three triples.

_TRIPLES = np.array([(a, b, c) for a in range(8) for b in range(a + 1, 8) for c in range(b + 1, 8)], np.int64)


@nb.njit(parallel=True)
def _mk_masks(q, add, mul, neg, maxhits):
    M = (q - 1) * (q - 1)
    nth = nb.get_num_threads()
    out = np.zeros((nth, maxhits), np.uint64)
    nout = np.zeros(nth, np.int64)
    T = _TRIPLES
    for th in nb.prange(nth):
        px = np.zeros(8, np.int64)
        py = np.zeros(8, np.int64)
        pz = np.zeros(8, np.int64)
        px[0], py[0], pz[0] = 1, 0, 0
        px[1], py[1], pz[1] = 0, 1, 0
        px[2], py[2], pz[2] = 0, 0, 1
        px[3], py[3], pz[3] = 1, 1, 1
        for c2 in range(th, M, nth):
            for c3 in range(M):
                for c4 in range(M):
                    for c5 in range(M):
                        cs = (c2, c3, c4, c5)
                        ok = True
                        for i in range(4):
                            x = 1 + cs[i] // (q - 1)
                            y = 1 + cs[i] % (q - 1)
                            if x == 1 and y == 1:
                                ok = False
                            px[4 + i], py[4 + i], pz[4 + i] = 1, x, y
                            for j in range(i):
                                if cs[j] == cs[i]:
                                    ok = False
                        if not ok:
                            continue      # repeated points: not a simple matroid on eight elements
                        mask = np.uint64(0)
                        deg = np.zeros(8, np.int64)
                        nl = 0
                        for t in range(56):
                            a, b, c = T[t, 0], T[t, 1], T[t, 2]
                            m1 = add[mul[py[b], pz[c]], neg[mul[pz[b], py[c]]]]
                            m2 = add[mul[pz[b], px[c]], neg[mul[px[b], pz[c]]]]
                            m3 = add[mul[px[b], py[c]], neg[mul[py[b], px[c]]]]
                            if add[add[mul[px[a], m1], mul[py[a], m2]], mul[pz[a], m3]] == 0:
                                mask |= np.uint64(1) << np.uint64(t)
                                deg[a] += 1
                                deg[b] += 1
                                deg[c] += 1
                                nl += 1
                        if nl != 7:
                            continue
                        good = deg[0] == 2 and deg[1] == 2 and deg[2] == 2
                        for i in range(3, 8):
                            if deg[i] != 3:
                                good = False
                        if good and nout[th] < maxhits:   # four-point lines are excluded afterwards
                            out[th, nout[th]] = mask      # (_pair_overlap_ok)
                            nout[th] += 1
    return out, nout


def mobius_kantor(x, maxhits=100000):
    """{labeled matroid (as a bitmask of triples): number of points over F_x} for the Mobius-Kantor strata."""
    add, mul = gf_tables(x)
    neg = np.array([int(np.where(add[a] == 0)[0][0]) for a in range(x)], np.int64)
    out, nout = _mk_masks(x, add, mul, neg, maxhits)
    assert nout.max() < maxhits
    hist = {}
    for th in range(len(nout)):
        for m in out[th, :nout[th]]:
            hist[int(m)] = hist.get(int(m), 0) + 1
    return hist


def _pair_overlap_ok(mask):
    ts = [tuple(_TRIPLES[t]) for t in range(56) if mask >> t & 1] + [(0, 1, 2)]
    return all(len(set(a) & set(b)) <= 1 for i, a in enumerate(ts) for b in ts[:i])


# ---- checks ------------------------------------------------------------------------------------------------------

def run(check, log=print, counts=None, mk_fields=(7, 9, 11, 13), recheck=(3, 5, 7, 9, 11, 13)):
    """The checks of Appendix A.2 on the stored counts (or on `counts`); `recheck` fields are recounted and compared."""
    stored = load()
    counts = counts or stored
    if recheck:
        fresh = {x: count(5, x, nch=4) for x in recheck}
        check(f"App A.2: recounting F_q for q in {list(recheck)} reproduces the stored counts",
              all(fresh[x] == stored[x] for x in recheck))
    check("App A.2: counts for every odd q <= 31 and q = 37 present and summing to (q-1)^8",
          sorted(counts) == sorted(FIT + CHECK) and all(sum(counts[x].values()) == (x - 1) ** 8 for x in counts))
    P, c = fit(counts)
    check("App A.2: the fit gives integer polynomials P_s and integers c_s",
          all(all(co.is_integer for co in sp.Poly(P[s], q).all_coeffs()) and c[s].is_integer for s in P))
    check("Table 11: P_s(q) and c_s as printed", all(sp.expand(P[s] - P35[s - 1]) == 0 and c[s] == C35[s - 1] for s in P))
    mism = [(x, s) for x in CHECK for s in P if P[s].subs(q, x) + c[s] * rho(x) != counts[x].get(s, 0)]
    check("App A.2: q = 3, 9, 27, 37 agree with P_s(q) + c_s rho(q) (not used in the fit)", not mism, str(mism or ""))
    check("App A.2: c_s = 0 for s <= 7", all(c[s] == 0 for s in range(1, 8)))
    check("Table 11: sum_s P_s = (q-1)^8 and sum_s c_s = 0",
          sp.expand(sum(P.values()) - (q - 1) ** 8) == 0 and sum(c.values()) == 0)
    W = {s: int(P[s].subs(q, 1) + 2 * c[s]) for s in P}
    check("Table 2: W_3,5 = P_s(1) + 2 c_s as printed", W == W35, str(W))

    def ml(K):
        return sum(w * s**K for s, w in W.items())
    eq35 = [188112, -849600, 1506240, -1286040, 487440, 480, -88440, 63180, -23040, 1610, -708, 780, 30, -45, 1]
    check("eq. (6): the coefficients of mldeg(3x5xK)", [W[s] for s in range(15, 0, -1)] == eq35)
    check("Table 3: 3x5xK for K = 2..6, and K = 1 gives 1",
          [ml(K) for K in range(2, 7)] == [391, 52711, 3797491, 183308911, 6785333491] and ml(1) == 1)
    check("App A.2: K = 2, 3, 4 agree with 2x3x5 (Cor 5.3), 3x3x5 (eq. 4), 3x4x5 (eq. 5)",
          (ml(2), ml(3), ml(4)) == (2 * 3**5 - 3 * 2**5 + 1,
                                    26 * 6**5 - 60 * 5**5 + 36 * 4**5 + 6 * 3**5 - 9 * 2**5 + 1, 3797491))
    check("App A.2: sum_s c_s s^K = 0 for K <= 4", all(sum(c[s] * s**K for s in c) == 0 for K in range(5)))
    check("Prop 6.1: the coefficient of 15^K is 188112 = mldeg X(3,8)", W[15] == 188112)

    for x in mk_fields:
        hist = mobius_kantor(x)
        expect = x - 2 - rho(x)
        check(f"App A.2: over F_{x}, 120 labeled Mobius-Kantor matroids, each stratum with q - 2 - rho(q) = {expect} points",
              len(hist) == 120 and set(hist.values()) == {expect} and all(_pair_overlap_ok(m) for m in hist),
              f"{len(hist)} matroids, point counts {sorted(set(hist.values()))}")
    # the explicit family for lines e1uc4, e1c3c5, e2c2c5, e2c3c4, e3uc5, e3c2c4, uc2c3
    a, b = sp.symbols("a b")
    cub = b**2 + (a**2 - 3 * a) * b + a
    sing = sp.solve([cub, sp.diff(cub, a), sp.diff(cub, b)], [a, b], dict=True)
    xx, yy = sp.symbols("x y")
    tc = sp.expand(cub.subs({a: xx + 1, b: yy + 1}))
    quad = sum(t for t in sp.Add.make_args(tc) if sp.Poly(t, xx, yy).total_degree() == 2)
    check("App A.2: the cubic has one singular point (1, 1), with tangent cone x^2 - xy + y^2",
          sing == [{a: 1, b: 1}] and all(sp.Poly(t, xx, yy).total_degree() >= 2 for t in sp.Add.make_args(tc))
          and sp.expand(quad - (xx**2 - xx * yy + yy**2)) == 0, str(quad))
