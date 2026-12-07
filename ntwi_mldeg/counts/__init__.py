"""Appendix A.1, A.2: the weights W_{3,4} and W_{3,5} from point counts over finite fields (checks, not proofs).

    primes   N_s(p) for I x J matrices over a prime field (used for 3 x 4 and 4 x 3, Appendix A.1)
    fq       N_s(q) for 3 x J matrices over any finite field F_q, q a prime power (used for 3 x 5, Appendix A.2)
    three5   the analysis of Appendix A.2: Table 11, the term rho(q), the Mobius-Kantor strata

The counts are stored in data/counts_3x4.json and data/counts_3x5.json; with recount=True they are recomputed
(3 x 4 and 4 x 3: about an hour; 3 x 5: about 6 hours on 32 cores).
"""
import json

import sympy as sp

from ..weights import DATA, weights
from . import three5

q = sp.symbols("q")
CACHE = DATA.parent / "cache"

PRIMES34 = [7, 11, 13, 17, 19, 23, 29, 31, 37]
TABLE10 = [sp.Integer(1), 21 * (q - 2), (q - 2) * (25 * q - 39), 3 * (q**3 + 27 * q**2 - 154 * q + 194),
           12 * (q - 3) * (5 * q**2 - 24 * q + 31), 6 * (q - 3) * (q**3 + q**2 - 8 * q - 15),
           (q - 3) * (13 * q**3 + 121 * q**2 - 1282 * q + 2192), 9 * (q - 3) * (15 * q**3 - 178 * q**2 + 674 * q - 782),
           22 * (q - 3) * (q - 5) * (q**3 - 13 * q**2 + 54 * q - 66),
           (q - 3) * (q - 5) * (q**4 - 20 * q**3 + 148 * q**2 - 468 * q + 498)]


def check_34(check, log=print, recount=False):
    """Appendix A.1: the counts for 3 x 4 matrices follow the polynomials of Table 10, whose values at 1 are W_{3,4};
    the counts for 4 x 3 matrices are the same."""
    stored = json.loads((DATA / "counts_3x4.json").read_text())
    cnt = {k: {int(p): {int(s): c for s, c in d.items()} for p, d in stored[k].items()} for k in ("3x4", "4x3")}
    if recount:
        from .primes import count
        new = {}
        for I, J in ((3, 4), (4, 3)):
            new[f"{I}x{J}"] = {}
            for p in PRIMES34:
                new[f"{I}x{J}"][p] = count(I, J, p)
                log(f"  {I} x {J} over F_{p}: done")
        check("Appendix A.1: the recounted point counts equal data/counts_3x4.json", new == cnt)
    c34 = cnt["3x4"]
    check("Table 10: N_s(p) is the printed polynomial for s = 1..10 and p = 7, 11, ..., 37",
          sorted(c34) == PRIMES34 and all(c34[p].get(s, 0) == TABLE10[s - 1].subs(q, p)
                                          for p in PRIMES34 for s in range(1, 11)) and
          all(set(c34[p]) <= set(range(1, 11)) for p in PRIMES34))
    check("Table 10: the polynomials sum to (q-1)^6 and their values at 1 are W_3,4",
          sp.expand(sum(TABLE10) - (q - 1) ** 6) == 0 and
          {s: int(P.subs(q, 1)) for s, P in enumerate(TABLE10, start=1)} == weights(3, 4)[0])
    check("Appendix A.1: the counts for 4 x 3 matrices equal those for 3 x 4 at every prime", cnt["4x3"] == c34)


def check_35(check, log=print, recount=False):
    """Appendix A.2: the weights W_{3,5} from the point counts over F_q, q <= 31 odd and q = 37."""
    CACHE.mkdir(exist_ok=True)
    counts = three5.recount(CACHE / "counts_3x5.json", log=log) if recount else None
    if recount:
        check("Appendix A.2: the recounted point counts equal data/counts_3x5.json", counts == three5.load())
    three5.run(check, log=log, counts=counts)


def _rank_mod(rows, p):
    rows = [list(r) for r in rows]
    rank, ncols = 0, len(rows[0]) if rows else 0
    for c in range(ncols):
        piv = next((i for i in range(rank, len(rows)) if rows[i][c] % p), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        inv = pow(rows[rank][c], p - 2, p)
        for i in range(len(rows)):
            if i != rank and rows[i][c] % p:
                f = rows[i][c] * inv % p
                rows[i] = [(a - f * b) % p for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def beta(A, p):
    """beta of the matroid of the columns of [Id | A] over F_p, from Crapo's definition: for X = R u S with R a set of
    unit vectors and S a set of columns of A, rk(X) = |R| + rank of A restricted to the other rows and to S."""
    I, J = len(A), len(A[0])
    total = 0
    for rm in range(2**I):
        R = [i for i in range(I) if rm >> i & 1]
        rest = [i for i in range(I) if not rm >> i & 1]
        for sm in range(2**J):
            cols = [j for j in range(J) if sm >> j & 1]
            r = len(R) + (_rank_mod([[A[i][j] for j in cols] for i in rest], p) if rest and cols else 0)
            total += (-1) ** (len(R) + len(cols)) * r
    return (-1) ** I * total


def check_binary(check, log=print):
    """Corollary 5.3 (one binary variable): W_{2,J} from point counts with beta computed from Crapo's definition,
    and the symmetry of Corollary 5.2, which the formula does not make apparent."""
    from math import prod

    from ..weights import mldeg_from, stirling2
    ok = True
    for J, primes in ((2, (5, 7, 11, 13)), (3, (5, 7, 11, 13)), (4, (5, 7, 11, 13)), (5, (5, 7, 11))):
        for p in primes:
            N = {}
            for m in range((p - 1) ** (J - 1)):
                xs = [1] + [1 + m // (p - 1) ** k % (p - 1) for k in range(J - 1)]
                s = beta([[1] * J, xs], p)
                N[s] = N.get(s, 0) + 1
            expect = {s: stirling2(J, s) * prod(p - i for i in range(2, s + 1)) for s in range(1, J + 1)}
            ok &= N == {s: c for s, c in expect.items() if c}
    check("Corollary 5.3: for J = 2..5 and primes p <= 13, the number of 2 x J matrices over F_p with beta = s is "
          "S(J, s) (p-2)(p-3)...(p-s), whose value at p = 1 is W_2,J(s) = (-1)^(s-1) (s-1)! S(J, s)",
          ok and all(stirling2(J, s) * prod(1 - i for i in range(2, s + 1)) == weights(2, J)[0][s]
                     for J in range(2, 6) for s in range(1, J + 1)))
    check("Corollary 5.2: mldeg(2 x J x K) = mldeg(2 x K x J) for 2 <= J, K <= 20",
          all(mldeg_from(weights(2, J)[0], 2, J, K) == mldeg_from(weights(2, K)[0], 2, K, J)
              for J in range(2, 21) for K in range(2, 21)))


def check_example(check, log=print):
    """Example 4.2: the line of structural zeros in the 3 x 3 x K model; the point counts for primes 5 <= q <= 23."""
    expect = [sp.Integer(1), 2 * q - 4, 4 * q - 8, 6 * q**2 - 29 * q + 34, (q - 2) * (q - 3) * (q - 4)]
    ok = True
    for p in (5, 7, 11, 13, 17, 19, 23):
        N = {}
        for x in range(1, p):
            for y in range(1, p):
                for z in range(1, p):
                    s = beta([[0, 1, 1], [1, 1, y], [1, x, z]], p)
                    N[s] = N.get(s, 0) + 1
        ok &= N == {s: int(P.subs(q, p)) for s, P in enumerate(expect, start=1) if P.subs(q, p)}
    Wp = {s: int(P.subs(q, 1)) for s, P in enumerate(expect, start=1)}
    check("Example 4.2: the counts are 1, 2q - 4, 4q - 8, 6q^2 - 29q + 34, (q-2)(q-3)(q-4) for primes 5 <= q <= 23",
          ok)
    check("Example 4.2: W' = (1, -2, -4, 11, -6), and -sum W'(s) s^K = 6*5^K - 11*4^K + 4*3^K + 2*2^K - 1, which is "
          "17, 169, 1289, 8521 for K = 2..5",
          Wp == {1: 1, 2: -2, 3: -4, 4: 11, 5: -6}
          and all(-sum(w * s**K for s, w in Wp.items()) == 6 * 5**K - 11 * 4**K + 4 * 3**K + 2 * 2**K - 1
                  for K in range(1, 10))
          and [-sum(w * s**K for s, w in Wp.items()) for K in (2, 3, 4, 5)] == [17, 169, 1289, 8521])
