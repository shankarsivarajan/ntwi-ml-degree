"""Exact chi(X(M)) for base-case matroids (every point on >= 3 lines), by an explicit parametrization.

Choose a frame (4 points, no three collinear) at e1, e2, e3, (1,1,1) and an order of the other points in which each
lies on at least one line through two earlier points.  A point on >= 2 such lines is their intersection; a point on
one line PQ is P + t Q with a new parameter t (t != 0, and t = infinity is Q itself, excluded).  The remaining lines of
M are polynomial equations in the parameters, and every triple not on a line of M gives an inequation.  Every
realization with the frame fixed arises exactly once, so X(M) is the resulting constructible set.
"""
import itertools

import sympy as sp

V = sp.Matrix


def setup(n, lines, choice=0):
    lines = [frozenset(L) for L in lines]
    col = lambda T: any(set(T) <= L for L in lines)  # noqa: E731
    best = None
    cands = []
    for F in itertools.permutations(range(n), 4):
        if F[0] > F[1] or any(col(T) for T in itertools.combinations(F, 3)):
            continue
        placed = list(F)
        order = []
        nparam = 0
        rest = [p for p in range(n) if p not in F]
        ok = True
        while rest:
            def through(p):
                ls = []
                for L in lines:
                    if p in L:
                        e = [q for q in L if q in placed]
                        if len(e) >= 2:
                            ls.append(tuple(e[:2]))
                return ls
            cand = sorted(rest, key=lambda p: -len(through(p)))
            p = cand[0]
            ls = through(p)
            if not ls:
                ok = False
                break
            order.append((p, ls[:2]))
            nparam += len(ls) == 1
            placed.append(p)
            rest.remove(p)
        if ok:
            cands.append((F, order, nparam))
        if ok and (best is None or nparam < best[2]):
            best = (F, order, nparam)
    if choice and best is not None:
        same = [c for c in cands if c[2] == best[2] and set(c[0]) != set(best[0])]
        # alternatives with the same number of parameters and a different frame (as a set)
        seen, alts = set(), []
        for c in same:
            if frozenset(c[0]) not in seen:
                seen.add(frozenset(c[0]))
                alts.append(c)
        if alts:
            best = alts[(choice - 1) % len(alts)]
    return lines, best


def realize(n, lines, choice=0):
    lines, (F, order, nparam) = setup(n, lines, choice)
    P = {F[0]: V([1, 0, 0]), F[1]: V([0, 1, 0]), F[2]: V([0, 0, 1]), F[3]: V([1, 1, 1])}
    params = []
    for p, ls in order:
        if len(ls) == 2:
            (a, b), (c, d) = ls
            P[p] = P[a].cross(P[b]).cross(P[c].cross(P[d]))
        else:
            (a, b), = ls
            t = sp.Symbol(f"t{len(params)}")
            params.append(t)
            P[p] = P[a] + t * P[b]
        P[p] = V([sp.expand(x) for x in P[p]])
    eqs, ineqs = [], []
    for T in itertools.combinations(range(n), 3):
        d = sp.expand(V.hstack(*(P[k] for k in T)).det())
        (eqs if any(set(T) <= L for L in lines) else ineqs).append(d)
    # each point a nonzero vector: implied by the inequations (a zero vector makes every triple through it vanish)
    eqs = [e for e in eqs if e != 0]
    return params, eqs, ineqs, F, order


def chi(n, lines, verbose=True):
    params, eqs, ineqs, F, order = realize(n, lines)
    if verbose:
        print(f"frame {F}, order {order}, params {params}")
    if any(g == 0 for g in ineqs):
        return 0          # a triple that must not be collinear is collinear identically: X(M) is empty
    ineq = [sp.factor_list(g)[1] for g in ineqs]
    factors = set()
    for fl in ineq:
        for f, _ in fl:
            factors.add(sp.Poly(f, *params).monic().as_expr() if params else f)
    if not params:
        bad = any(e != 0 for e in eqs) or any(f == 0 for f in factors)
        return 0 if bad else 1
    G = sp.groebner(eqs, *params, order="lex") if eqs else None
    if G is not None and list(G) == [1]:
        return 0
    if len(params) == 1:
        t = params[0]
        bad = sp.Mul(*[f for f in factors if f.has(t)])
        if G is None:
            # open subset of C: 1 - number of distinct roots of the inequations
            return 1 - sp.degree(sp.Poly(sp.sqf_part(bad), t))
        g = sp.Poly(G.exprs[0], t)
        g = sp.Poly(sp.sqf_part(g.as_expr()), t)
        common = sp.gcd(g, sp.Poly(bad, t))
        return g.degree() - common.degree()
    if len(params) == 2:
        gs = list(G.exprs) if G is not None else []
        if len(gs) > 1:
            raise NotImplementedError(f"2 parameters, groebner basis {G}")
        return chi2(params, gs[0] if gs else None, list(factors))
    raise NotImplementedError(f"{len(params)} parameters; groebner basis {G}")


def _nroots(P):
    """Number of distinct roots of a univariate Poly over a field (P nonzero)."""
    if P.degree() <= 0:
        return 0
    return P.degree() - sp.gcd(P, P.diff()).degree()


def chi2(params, g, factors):
    """chi of {g = 0 (or all of C^2 if g is None), all factors != 0} in C^2, by projecting to the first coordinate.
    Over each t0 the fibre is finite (or C minus finitely many points); its size is constant off the roots of the
    leading coefficient, the discriminant and the contents in t1, and at a root of an irreducible h(t0) it is computed
    over Q[t0]/(h), the same for all conjugate roots."""
    x, y = params
    f = sp.Mul(*factors)
    q = sp.Poly(f * (g if g is not None else 1), x, y)
    special = sp.Poly(1, x)
    for P in [q] + ([sp.Poly(g, x, y)] if g is not None else []):
        if P.as_expr().is_number:
            continue
        Py = sp.Poly(P.as_expr(), y)
        cont = sp.Poly(sp.gcd_list(list(Py.all_coeffs())), x)
        special *= cont * sp.Poly(Py.LC(), x)
        sq = sp.Poly(sp.sqf_part(P.as_expr()), x, y)
        if sp.Poly(sq.as_expr(), y).degree() > 0:
            special *= sp.Poly(sp.discriminant(sq.as_expr(), y), x)
    special = sp.Poly(sp.sqf_part(special.as_expr()) if not special.as_expr().is_number else 1, x)

    def fibre(K, at):
        F = sp.Poly(f.subs(x, at), y, domain=K) if K else sp.Poly(f, y, domain=sp.QQ.frac_field(x))
        if F.is_zero:
            return 0
        if g is None:
            return 1 - _nroots(F)
        Gp = sp.Poly(g.subs(x, at), y, domain=K) if K else sp.Poly(g, y, domain=sp.QQ.frac_field(x))
        if Gp.is_zero:
            return 1 - _nroots(F)      # a vertical line in the curve
        Gs = sp.Poly(sp.quo(Gp, sp.gcd(Gp, Gp.diff())), y) if Gp.degree() > 0 else Gp
        return _nroots(Gs) - _nroots(sp.gcd(Gs, F)) if Gs.degree() > 0 else 0

    from .nf import NF

    def fibre_nf(h):
        """The fibre over a root of the irreducible h, computed in Q[x]/(h) (the same for all conjugates)."""
        K = NF(h.as_expr(), x)
        F = K.poly(f, y)
        if not F:
            return 0
        if g is None:
            return 1 - K.nroots(F)
        Gp = K.poly(g, y)
        if not Gp:
            return 1 - K.nroots(F)
        if len(Gp) == 1:
            return 0
        # roots of g that are not roots of f: n(g) - n(gcd(g_sqfree, f))
        common = K.gcd(Gp, F)
        n_g = K.nroots(Gp)
        n_c = K.nroots(common) if len(common) > 1 else 0
        return n_g - n_c

    total = 0
    nspecial = 0
    for h, _ in sp.factor_list(special.as_expr())[1]:
        h = sp.Poly(h, x)
        if h.degree() == 0:
            continue
        total += h.degree() * fibre_nf(h)
        nspecial += h.degree()
    return total + (1 - nspecial) * fibre(None, None)
