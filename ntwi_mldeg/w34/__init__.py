"""Proposition 7.4: the weights W_{3,4}(s) exactly, by the column recursion of Section 7.2 (no point counts).

Pipeline (all arithmetic exact over Q, or over number fields via reduction at split primes with the incidence pattern
checked):
    vplane     the 25 line vectors of A2(v) and the 53 curves in the torus of v = (1, y, z)
    orbits     the 738 intersection points of the curves in the torus, in 344 Galois orbits
    assemble   chi of every stratum and F_v on it (fibre.F: Lemma 7.3; plane.phi: Lemma 7.2); W_{3,4}; Table 4
    checks     the steps of the proof that the assembly takes as given
`verify` writes the intermediate results to <out>/w34_*.json and reports each statement of Section 7.2 as a check;
it takes a few minutes on one core.
"""
import json
from collections import Counter
from pathlib import Path

import sympy as sp

from . import assemble, checks, orbits, vplane

# Table 4: (chi, F_v(1..10)) for the twelve level sets of v -> F_v
TABLE4 = [
    (120, [0, 0, 4, 30, -93, 47, -456, 1572, -1710, 606]),     # generic
    (-60, [0, 0, 4, 30, -93, 47, -454, 1566, -1704, 604]),     # lines d_i d_j, images
    (-60, [0, 0, 4, 30, -93, 45, -448, 1560, -1702, 604]),     # six conics
    (-30, [0, 0, 4, 30, -91, 37, -436, 1552, -1700, 604]),     # three conics
    (12, [0, 0, 4, 30, -93, 43, -438, 1542, -1688, 600]),      # 12 points, Q(sqrt -3)
    (12, [0, 0, 4, 30, -91, 33, -416, 1516, -1672, 596]),      # 12 points, Q(sqrt 5)
    (6, [0, 0, 4, 30, -91, 37, -432, 1540, -1688, 600]),       # 6 points, Q(sqrt -3)
    (2, [0, 0, 4, 30, -87, 17, -396, 1512, -1680, 600]),       # (1, w^2, w), (1, w, w^2)
    (-12, [0, 4, 0, -34, 0, 8, 280, -444, 186, 0]),            # lines u e_i
    (6, [0, 4, 0, -34, 0, 10, 274, -438, 184, 0]),             # 6 harmonic points on u e_i
    (3, [0, 4, 0, -32, -10, 28, 260, -434, 184, 0]),           # (1, +-1, +-1) != u
    (1, [1, -9, 6, 36, -60, 26, 0, 0, 0, 0]),                  # u
]


def _dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=str))


def verify(check, log=print, out=None):
    """Proposition 7.4, Lemma 7.2, and the statements of Section 7.2 and Table 4.  The computed arrangement, orbits
    and strata are written to out (default: cache/ in the repository) for inspection."""
    from ..weights import DATA, weights
    W34 = weights(3, 4)[0]
    out = Path(out) if out else DATA.parent / "cache"
    out.mkdir(exist_ok=True)
    y, z = sp.symbols("y z")

    bad, n = checks.lemma62_vs_crapo()
    check("Lemma 7.2: beta(P + x) formula agrees with Crapo's definition", bad == 0, f"{n} configurations")

    vp = vplane.compute()
    _dump(out / "w34_vplane.json", vp)
    curves = orbits.curve_exprs(vp["facs"])
    degs = Counter(sp.Poly(c, y, z).total_degree() for c in curves)
    check("Sec 7.2: A2(v) is spanned by 25 line vectors", len(vp["W"]) == 25)
    check("Sec 7.2: 53 curves in the torus (18 lines, 27 conics, 8 cubics), plus y and z",
          set(vp["facs"]) - {str(c).replace("**", "^") for c in curves} == {"y", "z"}
          and dict(degs) == {1: 18, 2: 27, 3: 8}, str(dict(degs)))
    check("Sec 7.2: u = (1, 1) lies on 32 of the curves", sum(c.subs({y: 1, z: 1}) == 0 for c in curves) == 32)
    missing = checks.curves_complete(vp)
    check("Sec 7.2: proportional or vanishing vectors only along the 53 curves (or y, z)", not missing, str(missing or ""))

    orb = orbits.compute(vp["facs"], C=7)
    _dump(out / "w34_orbits.json", orb)
    check("Sec 7.2: singular points of the cubics in the torus are intersection points",
          checks.cubic_singularities_in_curves(orb))
    orbs = orb["orbits"]
    npts = sum(o["deg"] for o in orbs)
    check("Sec 7.2: 738 intersection points in the torus, in 344 Galois orbits of degree <= 4",
          npts == 738 and len(orbs) == 344 and max(o["deg"] for o in orbs) <= 4,
          f"{npts} points, {len(orbs)} orbits, degrees {dict(sorted(Counter(o['deg'] for o in orbs).items()))}")
    orb13 = orbits.compute(vp["facs"], C=13)
    def sig(ob):
        return sorted((o["deg"], tuple(o["Z"])) for o in ob["orbits"])
    check("Sec 7.2: the orbits do not depend on the shear (C = 7 and C = 13)", sig(orb) == sig(orb13))

    log("  w34: assembling (about a minute)")
    res = assemble.compute(orb, log=log)
    _dump(out / "w34_strata.json", res)
    chis = Counter(st["chi"] for st in res["strata"] if st["kind"] == "curve")
    check("Sec 7.2: the open parts of the curves have chi in {-6, -32, -54}", set(chis) == {-6, -32, -54}, str(dict(chis)))
    check("Prop 7.4: W_3,4 = 1, -21, 14, 204, -288, 252, -2088, 4878, -4224, 1272", res["W"] == W34, str(res["W"]))

    ls = assemble.level_sets(res["strata"])
    got = sorted((chi, [F.get(s, 0) for s in range(1, 11)]) for chi, F in ls)
    check("Table 4: the twelve level sets of F_v, their chi and values", got == sorted(TABLE4), f"{len(ls)} level sets")
    check("Table 4: the level sets with u = (1, 1) give F_u = W_3,3",
          any(F == {1: 1, 2: -9, 3: 6, 4: 36, 5: -60, 6: 26} for _, F in ls))

    n, nbp, nbF = checks.irrational_patterns(vp, orb, res)
    check("Proof of Prop 7.4: 274 irrational orbits; incidence pattern of the 25 vectors preserved by reduction mod p",
          n == 274 and nbF == 0, f"{n} orbits, {nbp} primes rejected, {nbF} F mismatches")
    n, bad = checks.conjugates(orb, res)
    check("Prop 7.4: F agrees at all Galois conjugates of each irrational point (two primes each)", bad == 0, f"{n} evaluations")
    bad, n, inv_ok = checks.symmetry()
    check("Sec 7.2: beta(u,v,w,x) = beta(u,1/v,w/v,x/v), and F is invariant under S_3 x Z/2", bad == 0 and inv_ok,
          f"{bad}/{n} pointwise failures")
