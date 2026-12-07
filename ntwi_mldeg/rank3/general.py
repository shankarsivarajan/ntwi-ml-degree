"""Exact Euler characteristic of Z = {all E = 0, all U != 0} in C^k, for polynomials over Q.

Project away the last variable y.  For x' in C^{k-1} the fibre is the set of common roots of the equations involving
y, minus the roots of the product u of the inequations involving y; if those equations vanish identically it is C
minus the roots of u.  With D(h) the number of distinct roots of h(x', .) and G the gcd of the equations,
    chi(fibre) = D(G u) - D(u)          (or 1 - D(u) if G = 0, and 0 if u = 0).
D and gcds are computed by Euclid's algorithm with branching on whether each leading coefficient vanishes, so
C^{k-1} is partitioned into constructible cells {E' = 0, U' != 0} on which the fibre has constant chi; then
chi(Z) = sum over cells of chi(fibre) * chi(cell), recursively.  Each cell is exact: its conditions are exactly the
branch conditions, and on it every division is by a leading coefficient that is nonzero.
"""
import sympy as sp


def prim(p):
    """p divided by its numeric content (same zero set)."""
    p = sp.expand(p)
    if p == 0 or p.is_number:
        return p
    return sp.expand(sp.primitive(p)[1])


class Cell:
    def __init__(self, gens, E=(), U=()):
        self.gens = tuple(gens)
        self.E = list(E)
        self.U = list(U)
        self._gb = None

    def gb(self):
        if self._gb is None:
            self._gb = sp.groebner(self.E, *self.gens, order="grevlex", domain="QQ") if self.E and self.gens else None
        return self._gb

    def red(self, p):
        p = sp.expand(p)
        if p == 0 or not self.gens:
            return p
        G = self.gb()
        return sp.expand(G.reduce(p)[1]) if G is not None else p

    def empty(self):
        if any(sp.expand(e) != 0 and sp.sympify(e).is_number for e in self.E):
            return True
        G = self.gb()
        if G is not None and list(G.exprs) == [1]:
            return True
        return any(self.red(u) == 0 for u in self.U)

    def with_eq(self, p):
        return Cell(self.gens, self.E + [prim(p)], self.U)

    def with_ineq(self, p):
        return Cell(self.gens, self.E, self.U + [prim(p)])


def coeffs(h, y):
    P = sp.Poly(h, y)
    return [sp.expand(c) for c in P.all_coeffs()]  # highest first


def from_coeffs(cs, y):
    d = len(cs) - 1
    return sp.expand(sum(c * y ** (d - i) for i, c in enumerate(cs)))


def lead(cell, h, y):
    """Yield (cell', h') with h' = h on cell' and either h' = 0 or lc_y(h') != 0 on cell'."""
    cs = coeffs(h, y) if sp.expand(h) != 0 else [0]
    cur = cell
    for i, c in enumerate(cs):
        c = cur.red(c)
        if c == 0:
            continue
        if c.is_number:
            yield cur, from_coeffs([cur.red(x) for x in cs[i:]], y)
            return
        nz = cur.with_ineq(c)
        if not nz.empty():
            yield nz, from_coeffs([nz.red(x) for x in cs[i:]], y)
        cur = cur.with_eq(c)
        if cur.empty():
            return
    yield cur, sp.Integer(0)


def gcd_branch(cell, A, B, y):
    """Yield (cell', G) with G(x', .) a gcd of A(x', .), B(x', .) for x' in cell' (G = 0 if both vanish)."""
    for c1, B1 in lead(cell, B, y):
        if B1 == 0:
            for c2, A1 in lead(c1, A, y):
                yield c2, A1
            continue
        if sp.degree(B1, y) == 0:
            yield c1, sp.Integer(1)
            continue
        for c2, A1 in lead(c1, A, y):
            if A1 == 0:
                yield c2, B1
                continue
            if sp.degree(A1, y) < sp.degree(B1, y):
                yield from gcd_branch(c2, B1, A1, y)
                continue
            r = sp.expand(sp.prem(A1, B1, y))
            if r == 0:
                yield c2, B1
                continue
            # divide by the content in y: where it vanishes, r = 0 and the gcd is B1
            cont, rt = sp.Poly(r, y).primitive() if r.has(y) else (r, sp.Integer(1))
            cont = sp.expand(cont.as_expr() if hasattr(cont, "as_expr") else cont)
            rt = sp.expand(rt.as_expr() if hasattr(rt, "as_expr") else rt)
            if sp.sympify(cont).is_number:
                yield from gcd_branch(c2, B1, prim(r), y)
                continue
            nz = c2.with_ineq(cont)
            if not nz.empty():
                yield from gcd_branch(nz, B1, prim(rt), y)
            z = c2.with_eq(cont)
            if not z.empty():
                yield z, B1


def D_branch(cell, h, y):
    """Yield (cell', D) with D = number of distinct roots of h(x', .) on cell' (None if h vanishes identically)."""
    for c1, h1 in lead(cell, h, y):
        if h1 == 0:
            yield c1, None
            continue
        d = sp.degree(h1, y)
        if d == 0:
            yield c1, 0
            continue
        for c2, g in gcd_branch(c1, h1, sp.diff(h1, y), y):
            for c3, g1 in lead(c2, g, y):
                yield c3, d - (sp.degree(g1, y) if g1 != 0 else d)


def sqfree_branch(cell, h, y):
    """Yield (cell', h') with h' squarefree in y having the same roots as h(x', .) on cell' (h' = None if h = 0)."""
    for c1, h1 in lead(cell, h, y):
        if h1 == 0:
            yield c1, None
            continue
        if sp.degree(h1, y) <= 0:
            yield c1, h1
            continue
        for c2, g in gcd_branch(c1, h1, sp.diff(h1, y), y):
            for c3, g1 in lead(c2, g, y):
                if sp.degree(g1, y) <= 0:
                    yield c3, h1
                else:
                    yield c3, sp.expand(sp.quo(sp.expand(sp.Poly(g1, y).LC() ** (sp.degree(h1, y) - sp.degree(g1, y) + 1) * h1), g1, y))


def remove_roots(cell, G, fs, y):
    """G squarefree with nonzero lc on cell. Yield (cell', G') with roots(G') = roots(G) minus the roots of every f."""
    if not fs:
        yield cell, G
        return
    f = fs[0]
    if sp.degree(G, y) <= 0:
        yield cell, G
        return
    for c1, g in gcd_branch(cell, G, f, y):
        for c2, g1 in lead(c1, g, y):
            if g1 == 0 or sp.degree(g1, y) <= 0:
                yield from remove_roots(c2, G, fs[1:], y)
            else:
                lc = sp.Poly(g1, y).LC()
                q = sp.expand(sp.quo(sp.expand(lc ** (sp.degree(G, y) - sp.degree(g1, y) + 1) * G), g1, y))
                for c3, q1 in lead(c2, q, y):
                    yield from remove_roots(c3, q1, fs[1:], y)


def union_count(cell, fs, y, R=None):
    """Yield (cell', N) with N = number of distinct roots of prod fs on cell' (None if some f vanishes identically)."""
    if not fs:
        yield cell, (0 if R is None else sp.degree(R, y))
        return
    for c1, f1 in sqfree_branch(cell, fs[0], y):
        if f1 is None:
            yield c1, None
            continue
        if sp.degree(f1, y) <= 0:
            yield from union_count(c1, fs[1:], y, R)
            continue
        if R is None:
            yield from union_count(c1, fs[1:], y, f1)
            continue
        for c2, f2 in remove_roots(c1, f1, [R], y):
            R2 = R if sp.degree(f2, y) <= 0 else sp.expand(R * f2)
            yield from union_count(c2, fs[1:], y, R2)


def chi(gens, E, U, depth=0):
    """chi of {E = 0, U != 0} in C^len(gens)."""
    gens = tuple(gens)
    E = [sp.expand(e) for e in E if sp.expand(e) != 0]
    U = [sp.expand(u) for u in U]
    if any(u == 0 for u in U) or any(e.is_number for e in E):
        return 0
    U = [u for u in U if not u.is_number]
    if not gens:
        return 1
    if E:
        G = sp.groebner(E, *gens, order="grevlex", domain="QQ")
        if list(G.exprs) == [1]:
            return 0
        E = list(G.exprs)
    if len(gens) == 2 and len(E) <= 1:
        from . import param as base
        fac = []
        for u in U:
            for f, _ in sp.factor_list(u)[1]:
                if not f.is_number and f not in fac:
                    fac.append(f)
        return base.chi2(list(gens), E[0] if E else None, fac)
    # project along the variable of lowest degree in the equations
    if E:
        y = min(gens, key=lambda v: (max(sp.degree(e, v) for e in E) or 99, -gens.index(v)))
    else:
        y = gens[-1]
    xs = tuple(v for v in gens if v != y)
    Ey = [e for e in E if e.has(y)]
    Uy = [u for u in U if u.has(y)]
    base_cell = Cell(xs, [e for e in E if not e.has(y)], [u for u in U if not u.has(y)])
    if base_cell.empty():
        return 0
    total = 0
    cells = [(base_cell, Ey[0] if Ey else None)]
    for e in Ey[1:]:
        cells = [(c2, G2) for c, G in cells for c2, G2 in gcd_branch(c, G, e, y)]
    pieces = []
    for c, G in cells:
        if G is None:
            for c2, N in union_count(c, Uy, y):
                if N is not None:
                    pieces.append((c2, 1 - N))
            continue
        for c2, Gs in sqfree_branch(c, G, y):
            if Gs is None:            # equations vanish identically: the fibre is C minus the roots of U
                for c3, N in union_count(c2, Uy, y):
                    if N is not None:
                        pieces.append((c3, 1 - N))
                continue
            if sp.degree(Gs, y) <= 0:
                continue
            for c3, G3 in remove_roots(c2, Gs, Uy, y):
                # u vanishing identically on c3 makes the fibre empty; remove_roots then leaves G3 = 0 or constant
                d = sp.degree(G3, y) if G3 != 0 else 0
                if d > 0:
                    pieces.append((c3, d))
    for c, v in pieces:
        if v:
            total += v * chi(xs, c.E, c.U, depth + 1)
    return total


def chi_base(n, lines, choice=0):
    """chi(X(M)) via the parametrization of base.py (choice > 0: an alternative frame) and this solver."""
    from . import param as base
    params, eqs, ineqs, F, order = base.realize(n, lines, choice)
    if any(g == 0 for g in ineqs):
        return 0
    U = []
    for g in ineqs:
        for f, _ in sp.factor_list(g)[1]:
            if not f.is_number and f not in U:
                U.append(f)
    return chi(params, eqs, U)
