"""Exact chi(X(M)) for rank-4 base cases by an explicit parametrization (cf. strata/param.py for rank 3).

Frame: five points, no four coplanar, at e1..e4, (1,1,1,1).  Each further point x, in a chosen order, is
  determined   as line(p,q) meet plane(a,b,c) (the matroid gives rank(pqabc) = 4), or as the meet of three planes
               whose spans are not a pencil by the matroid;
  on a line    x = p + t q            (x != q, as x and q are distinct points);
  on a plane   x = p + t q + u r      (the matroid gives x off line(q, r));
  free         x = p + t q + u r + v s  (the matroid gives x off plane(q, r, s)).
Each realization with the frame fixed arises exactly once.  A simple rank-4 matroid is realized exactly when the
4 x 4 determinants of its bases are nonzero and those of its non-bases vanish.
"""
import itertools

import sympy as sp

from ..rank3 import general
from .recursion import bits

Vm = sp.Matrix


def det4(a, b, c, d):
    return sp.expand(Vm.hstack(a, b, c, d).det())


def normal(a, b, c):
    """n with n . x = det(a, b, c, x)"""
    M = Vm.hstack(a, b, c)
    return Vm([sp.expand((-1) ** (i + 3) * M.extract([j for j in range(4) if j != i], [0, 1, 2]).det()) for i in range(4)])


def cross4(n1, n2, n3):
    M = Vm.hstack(n1, n2, n3)
    return Vm([sp.expand((-1) ** i * M.extract([j for j in range(4) if j != i], [0, 1, 2]).det()) for i in range(4)])


def plan(M, F):
    """Greedy order after the frame F; returns list of (x, kind, data) and the parameter count."""
    placed = list(F)
    rk = lambda S: M.rank(sum(1 << i for i in set(S)))  # noqa: E731  (set: an index may repeat)
    rest = [p for p in range(M.n) if p not in F]
    steps, npar = [], 0
    while rest:
        best = None
        for x in rest:
            opts = []
            lines = [L for L in M.lines if L >> x & 1 and len([p for p in bits(L) if p in placed]) >= 2]
            planes = [H for H in M.planes if H >> x & 1 and rk([p for p in bits(H) if p in placed]) == 3]
            for L in lines:
                p, q = [p for p in bits(L) if p in placed][:2]
                for H in planes:
                    pts = [a for a in bits(H) if a in placed]
                    for a, b, c in itertools.combinations(pts, 3):
                        if rk([a, b, c]) == 3 and rk([p, q, a, b, c]) == 4:
                            opts.append((0, ("lineplane", p, q, a, b, c)))
                            break
                for L2 in lines:
                    if L2 != L:
                        r, s = [p for p in bits(L2) if p in placed][:2]
                        for u in placed:
                            if rk([p, q, r, s, u]) == 4:
                                opts.append((0, ("lineplane", p, q, r, s, u)))
                                break
            tri = []
            for H in planes:
                pts = [a for a in bits(H) if a in placed]
                for a, b, c in itertools.combinations(pts, 3):
                    if rk([a, b, c]) == 3:
                        tri.append((H, (a, b, c)))
                        break
            for (H1, t1), (H2, t2), (H3, t3) in itertools.combinations(tri, 3):
                Hs = [H1 & ~(1 << x), H2 & ~(1 << x), H3 & ~(1 << x)]
                # not a pencil by the matroid: some pairwise meet has a point off the third plane
                if any((Hs[(i + 1) % 3] & Hs[(i + 2) % 3]) & ~Hs[i] for i in range(3)):
                    opts.append((0, ("threeplanes", t1, t2, t3)))
            if lines:
                p, q = [p for p in bits(lines[0]) if p in placed][:2]
                opts.append((1, ("line", p, q)))
            for (H1, t1), (H2, t2) in itertools.combinations(tri, 2):
                common = [p for p in bits(H1 & H2) if p in placed and p != x]
                if rk([a for a in bits(H1 | H2) if a in placed]) == 4 and common:
                    p = common[0]
                    for T in itertools.combinations(placed, 3):
                        if rk(list(T)) == 3 and rk(list(T) + [p]) == 4:
                            opts.append((1, ("twoplanes", t1, t2, T, p)))
                            break
            for H, (a, b, c) in tri:
                for p, q, r in itertools.permutations((a, b, c)):
                    if rk([x, q, r]) == 3:
                        opts.append((2, ("plane", p, q, r)))
                        break
            for B4 in itertools.combinations(placed, 4):
                if rk(list(B4)) == 4:
                    for p, q, r, s in itertools.permutations(B4):
                        if rk([x, q, r, s]) == 4:
                            opts.append((3, ("free", p, q, r, s)))
                            break
                    break
            k, data = min(opts, key=lambda o: o[0])
            if best is None or k < best[0]:
                best = (k, x, data)
        k, x, data = best
        steps.append((x, data))
        placed.append(x)
        rest.remove(x)
        npar += k
    return steps, npar


def realize(M, choice=0):
    """choice = 0: the frame giving the fewest parameters; choice = k > 0: the k-th next frame (a different
    frame, order, and coordinates), for an independent computation."""
    rk = lambda S: M.rank(sum(1 << i for i in set(S)))  # noqa: E731  (set: an index may repeat)
    cands = []
    for F in itertools.combinations(range(M.n), 5):
        if all(rk(list(q)) == 4 for q in itertools.combinations(F, 4)):
            steps, npar = plan(M, F)
            cands.append((npar, F, steps))
    cands.sort(key=lambda c: (c[0], c[1]))
    npar, F, steps = cands[min(choice, len(cands) - 1)]
    P = {F[0]: Vm([1, 0, 0, 0]), F[1]: Vm([0, 1, 0, 0]), F[2]: Vm([0, 0, 1, 0]), F[3]: Vm([0, 0, 0, 1]),
         F[4]: Vm([1, 1, 1, 1])}
    params = []

    def new():
        t = sp.Symbol(f"t{len(params)}")
        params.append(t)
        return t
    for x, data in steps:
        kind = data[0]
        if kind == "lineplane":
            p, q, a, b, c = data[1:]
            nrm = normal(P[a], P[b], P[c])
            P[x] = (nrm.dot(P[q])) * P[p] - (nrm.dot(P[p])) * P[q]
        elif kind == "threeplanes":
            P[x] = cross4(*[normal(*[P[i] for i in t]) for t in data[1:]])
        elif kind == "twoplanes":
            t1, t2, T, p = data[1:]
            w = cross4(normal(*[P[i] for i in t1]), normal(*[P[i] for i in t2]), normal(*[P[i] for i in T]))
            P[x] = w + new() * P[p]
        elif kind == "line":
            P[x] = P[data[1]] + new() * P[data[2]]
        elif kind == "plane":
            P[x] = P[data[1]] + new() * P[data[2]] + new() * P[data[3]]
        else:
            P[x] = P[data[1]] + new() * P[data[2]] + new() * P[data[3]] + new() * P[data[4]]
        P[x] = Vm([sp.expand(v) for v in P[x]])
    eqs, ineqs = [], []
    for Q in itertools.combinations(range(M.n), 4):
        d = det4(*[P[i] for i in Q])
        (ineqs if rk(list(Q)) == 4 else eqs).append(d)
    return params, [e for e in eqs if e != 0], ineqs, npar


def chi(M, choice=0):
    params, eqs, ineqs, npar = realize(M, choice)
    if any(g == 0 for g in ineqs):
        return 0
    if not params:
        return 0 if any(e != 0 for e in eqs) else 1
    U = []
    for g in ineqs:
        for f, _ in sp.factor_list(g)[1]:
            if not f.is_number and f not in U:
                U.append(f)
    return general.chi(params, eqs, U)
