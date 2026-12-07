"""Independent check of base values: count #X(M)(F_p) by brute-force backtracking over P^2(F_p).

Shares no code with base.py / gen.py / nf.py: it reads only the matroid (n, lines).  A frame (the first four
elements, in lexicographic order, no three on a line) is fixed at e1, e2, e3, (1,1,1); the other elements are placed
greedily (most constrained first).  An element on >= 2 lines through placed points is their intersection; on one,
it ranges over that line; otherwise over all of P^2.  Every candidate is checked against every pair of placed points:
collinear iff the three lie on a line of M.  Hence the count is exactly #X(M)(F_p).

If X(M) spreads out over Z[zeta_N, 1/S] and #X(M)(F_p) = P(p) for all good p = 1 mod N, then by Katz (appendix to
Hausel--Rodriguez-Villegas) the E-polynomial of X(M)_C is P, and chi(X(M)) = P(1).  pointcounts.fit looks for the
least N for which every residue class is fitted by a polynomial of degree <= dim, verified on extra primes.
"""
import itertools

import numpy as np
from numba import njit


def setup(n, lines):
    lines = [sorted(L) for L in lines]
    on = np.zeros((n, n, n), dtype=np.bool_)
    for L in lines:
        for a, b, c in itertools.permutations(L, 3):
            on[a, b, c] = True
    frame = next(f for f in itertools.combinations(range(n), 4)
                 if not any(on[a, b, c] for a, b, c in itertools.combinations(f, 3)))
    order = list(frame)
    rest = [v for v in range(n) if v not in frame]
    cons = []  # per step: list of (a, b) pairs of placed points, one per line of M through v
    while rest:
        best = None
        for v in rest:
            pairs = []
            for L in lines:
                if v in L:
                    placed = [u for u in L if u in order]
                    if len(placed) >= 2:
                        pairs.append((placed[0], placed[1]))
            key = (min(len(pairs), 2), len(pairs), -v)
            if best is None or key > best[0]:
                best = (key, v, pairs)
        _, v, pairs = best
        order.append(v)
        rest.remove(v)
        cons.append(pairs)
    pos = {v: i for i, v in enumerate(order)}
    m = n
    onp = np.zeros((m, m, m), dtype=np.bool_)  # in order positions
    for a in range(n):
        for b in range(n):
            for c in range(n):
                onp[pos[a], pos[b], pos[c]] = on[a, b, c]
    K = np.zeros(m, dtype=np.int64)
    CA = np.zeros((m, 3), dtype=np.int64)
    CB = np.zeros((m, 3), dtype=np.int64)
    for s, pairs in enumerate(cons, start=4):
        K[s] = len(pairs)
        for t, (a, b) in enumerate(pairs[:3]):
            CA[s, t], CB[s, t] = pos[a], pos[b]
    # extra constraint lines beyond 3 are still enforced by the pair checks
    return onp, K, CA, CB, order


@njit(cache=True)
def norm(x, p, inv):
    for i in range(3):
        if x[i] % p != 0:
            c = inv[x[i] % p]
            for j in range(3):
                x[j] = (x[j] * c) % p
            return True
    return False


@njit(cache=True)
def cross(a, b, out, p):
    out[0] = (a[1] * b[2] - a[2] * b[1]) % p
    out[1] = (a[2] * b[0] - a[0] * b[2]) % p
    out[2] = (a[0] * b[1] - a[1] * b[0]) % p


@njit(cache=True)
def count(onp, K, CA, CB, p):
    m = onp.shape[0]
    inv = np.zeros(p, dtype=np.int64)
    for a in range(1, p):
        r = 1
        e = p - 2
        b = a
        while e > 0:
            if e & 1:
                r = (r * b) % p
            b = (b * b) % p
            e >>= 1
        inv[a] = r
    P = np.zeros((m, 3), dtype=np.int64)
    P[0, 0] = 1
    P[1, 1] = 1
    P[2, 2] = 1
    P[3, 0] = 1
    P[3, 1] = 1
    P[3, 2] = 1
    Lp = np.zeros((m, m, 3), dtype=np.int64)  # line through placed i < j
    tmp = np.zeros(3, dtype=np.int64)
    for j in range(4):
        for i in range(j):
            cross(P[i], P[j], tmp, p)
            norm(tmp, p, inv)
            Lp[i, j] = tmp
    # line through constraint pair for level s, base point and direction for single-line enumeration
    size = np.zeros(m, dtype=np.int64)
    idx = np.zeros(m, dtype=np.int64)
    total = 0
    s = 4
    if s == m:
        return 1
    idx[s] = -1
    x = np.zeros(3, dtype=np.int64)
    l1 = np.zeros(3, dtype=np.int64)
    l2 = np.zeros(3, dtype=np.int64)
    while s >= 4:
        idx[s] += 1
        if idx[s] == 0:
            k = K[s]
            if k >= 2:
                size[s] = 1
            elif k == 1:
                size[s] = p + 1
            else:
                size[s] = p * p + p + 1
        if idx[s] >= size[s]:
            s -= 1
            continue
        c = idx[s]
        k = K[s]
        if k >= 2:
            cross(P[CA[s, 0]], P[CB[s, 0]], l1, p)
            cross(P[CA[s, 1]], P[CB[s, 1]], l2, p)
            cross(l1, l2, x, p)
        elif k == 1:
            a = P[CA[s, 0]]
            b = P[CB[s, 0]]
            if c == p:
                for t in range(3):
                    x[t] = b[t]
            else:
                for t in range(3):
                    x[t] = (a[t] + c * b[t]) % p
        else:
            if c < p * p:
                x[0] = 1
                x[1] = c // p
                x[2] = c % p
            elif c < p * p + p:
                x[0] = 0
                x[1] = 1
                x[2] = c - p * p
            else:
                x[0] = 0
                x[1] = 0
                x[2] = 1
        if not norm(x, p, inv):
            continue
        ok = True
        for i in range(s):
            if x[0] == P[i, 0] and x[1] == P[i, 1] and x[2] == P[i, 2]:
                ok = False
                break
        if ok:
            for j in range(1, s):
                for i in range(j):
                    d = (Lp[i, j, 0] * x[0] + Lp[i, j, 1] * x[1] + Lp[i, j, 2] * x[2]) % p
                    if (d == 0) != onp[i, j, s]:
                        ok = False
                        break
                if not ok:
                    break
        if not ok:
            continue
        P[s] = x
        if s == m - 1:
            total += 1
            continue
        for i in range(s):
            cross(P[i], P[s], tmp, p)
            norm(tmp, p, inv)
            Lp[i, s] = tmp
        s += 1
        idx[s] = -1
    return total


def primes(lo, hi):
    return [q for q in range(lo, hi + 1) if q > 1 and all(q % d for d in range(2, int(q ** 0.5) + 1))]


def run(n, lines, ps):
    onp, K, CA, CB, order = setup(n, lines)
    return {p: int(count(onp, K, CA, CB, p)) for p in ps}
