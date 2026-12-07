"""The fibre function F_v(s) = chi{(w, x) : beta(M_[u|v|w|x]) = s} of Section 7.2.

By Lemma 7.3, phi(P_v + w) is constant on the cells of the second-level arrangement A2(v): the lines of A(P_v), the
coordinate lines, and the lines through a point of P_v and an intersection point of two lines of A(P_v).  F_v is the
sum over the cells (intersection points in the torus, open parts of lines, complement) of chi(cell) * phi(P_v + w)
for w in the cell.  With check=True every non-point cell is evaluated at two random representatives and the values are
required to agree (a test of Lemma 7.3, not needed for the result).
"""
import random
from itertools import combinations

from .plane import COORD, E, U, arrangement, cross, current_modulus, dot, in_torus, phi, prim


def second_level(D):
    lines = set(arrangement(D))
    verts = {cross(a, b) for a, b in combinations(list(lines), 2)} | set(D)
    verts.discard((0, 0, 0))
    lines2 = lines | set(COORD)
    for a in D:
        for q in verts:
            L = cross(a, q)
            if L != (0, 0, 0):
                lines2.add(L)
    return lines2


def _points_on(L, rng, other_lines, k):
    """k distinct points of L in the torus on no other line of the arrangement."""
    basis = [v for v in (cross(L, e) for e in E) if v != (0, 0, 0)]
    a = basis[0]
    b = next(v for v in basis[1:] if cross(a, v) != (0, 0, 0))
    p_mod = current_modulus()
    out = []
    while len(out) < k:
        s, t = (rng.randint(-400, 400), rng.randint(1, 400)) if p_mod is None else (rng.randrange(p_mod), 1)
        p = prim(tuple(s * x + t * y for x, y in zip(a, b)))
        if p == (0, 0, 0) or not in_torus(p) or p in out or any(dot(p, M) == 0 for M in other_lines if M != L):
            continue
        out.append(p)
    return out


def _generic_points(rng, lines, k):
    p_mod = current_modulus()
    out = []
    while len(out) < k:
        if p_mod is None:
            p = prim((1, rng.randint(-10**6, 10**6), rng.randint(-10**6, 10**6)))
        else:
            p = prim((1, rng.randrange(p_mod), rng.randrange(p_mod)))
        if in_torus(p) and all(dot(p, L) for L in lines):
            out.append(p)
    return out


def F(v, rng=None, check=True):
    """F_v as a dict s -> chi, for a point v = (v1, v2, v3) of the torus (over Q, or over F_p under plane.modulus)."""
    rng = rng or random.Random(1)
    base = E + [U, v]
    D = sorted(set(prim(p) for p in base))
    L2 = sorted(second_level(D))
    tverts = sorted({q for a, b in combinations(L2, 2) if (q := cross(a, b)) != (0, 0, 0) and in_torus(q)})
    total = {}

    def acc(ph, c):
        for s, x in ph.items():
            total[s] = total.get(s, 0) + c * x

    for q in tverts:
        acc(phi(base + [q]), 1)
    chi_lines = 0
    for L in L2:
        if L in COORD:
            continue
        chiL = 2 - len({cross(L, C) for C in COORD}) - sum(1 for q in tverts if dot(q, L) == 0)
        chi_lines += chiL
        reps = _points_on(L, rng, L2, 2 if check else 1)
        ph = phi(base + [reps[0]])
        if check and phi(base + [reps[1]]) != ph:
            raise AssertionError(f"Lemma 7.3 test: phi not constant on a line cell (v={v}, L={L})")
        acc(ph, chiL)
    reps = _generic_points(rng, L2, 2 if check else 1)
    ph = phi(base + [reps[0]])
    if check and phi(base + [reps[1]]) != ph:
        raise AssertionError(f"Lemma 7.3 test: phi not constant on the open cell (v={v})")
    acc(ph, -chi_lines - len(tverts))
    return {s: x for s, x in sorted(total.items()) if x}
