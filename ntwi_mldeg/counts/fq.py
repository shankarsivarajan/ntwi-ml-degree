"""Point counts N_s(q) = #{A in T_{3,J}(F_q) : beta(M_A) = s} over a finite field F_q, q a prime or a prime power.

M_A is the matroid of the points e1, e2, e3, u = (1,1,1) and the columns (1, x_j, y_j) of A in P^2(F_q).  After
removing repeated points (parallel-element rule), beta = C(n-2, 2) - sum over lines with c >= 3 points of C(c-1, 2)
(equation (7)).  The columns after u are enumerated as multisets with multinomial weights.  The work is split into
chunks that are checkpointed, so an interrupted count resumes.
"""
import itertools
import json
import time
from math import comb
from pathlib import Path

import numba as nb
import numpy as np


def gf_tables(q):
    """Addition and multiplication tables of F_q on the codes 0..q-1, with 0 = zero and 1 = one."""
    p = next(d for d in range(2, q + 1) if q % d == 0)
    e, t = 0, q
    while t > 1:
        t //= p
        e += 1
    assert p ** e == q, f"{q} is not a prime power"
    if e == 1:
        a = np.arange(q)
        return (a[:, None] + a[None, :]) % q, (a[:, None] * a[None, :]) % q

    def polmul(u, v, mod):   # in F_p[t]/(mod), coefficients low to high, mod monic of degree e
        r = [0] * (2 * e - 1)
        for i, x in enumerate(u):
            for j, y in enumerate(v):
                r[i + j] = (r[i + j] + x * y) % p
        for k in range(len(r) - 1, e - 1, -1):
            c = r[k]
            if c:
                for s in range(e + 1):
                    r[k - e + s] = (r[k - e + s] - c * mod[s]) % p
        return r[:e]

    def is_irreducible(mod):   # t^(p^e) = t and t^(p^d) != t for proper divisors d of e
        x = [0] * e
        x[1] = 1
        def power(n):
            res, b = [1] + [0] * (e - 1), x
            while n:
                if n & 1:
                    res = polmul(res, b, mod)
                b = polmul(b, b, mod)
                n >>= 1
            return res
        return power(p ** e) == x and all(power(p ** d) != x for d in range(1, e) if e % d == 0)

    mod = next(list(c) + [1] for c in itertools.product(range(p), repeat=e) if c[0] and is_irreducible(list(c) + [1]))
    elems = list(itertools.product(range(p), repeat=e))
    code = {el: i for i, el in enumerate(elems)}
    add = np.zeros((q, q), np.int64)
    mul = np.zeros((q, q), np.int64)
    for u in elems:
        for v in elems:
            add[code[u], code[v]] = code[tuple((a + b) % p for a, b in zip(u, v))]
            mul[code[u], code[v]] = code[tuple(polmul(list(u), list(v), mod))]
    zero, one = code[(0,) * e], code[(1,) + (0,) * (e - 1)]
    order = [zero, one] + [c for c in range(q) if c not in (zero, one)]
    pos = np.empty(q, np.int64)
    pos[order] = np.arange(q)
    return pos[add[np.ix_(order, order)]], pos[mul[np.ix_(order, order)]]


@nb.njit(cache=True)
def beta_points(px, py, pz, npts, add, mul, neg):
    """beta of npts distinct points of P^2(F_q) spanning the plane, by equation (7)."""
    tot = 0
    for i in range(npts):
        for j in range(i + 1, npts):
            l0 = add[mul[py[i], pz[j]], neg[mul[pz[i], py[j]]]]
            l1 = add[mul[pz[i], px[j]], neg[mul[px[i], pz[j]]]]
            l2 = add[mul[px[i], py[j]], neg[mul[py[i], px[j]]]]
            first = True
            c = 0
            for k in range(npts):
                if add[add[mul[l0, px[k]], mul[l1, py[k]]], mul[l2, pz[k]]] == 0:
                    c += 1
                    if k < j and k != i:
                        first = False     # count each line once, at its two smallest points
            if first and c >= 3:
                tot += (c - 1) * (c - 2) // 2
    return (npts - 2) * (npts - 3) // 2 - tot


@nb.njit(parallel=True)
def _count_chunk(J, q, add, mul, neg, nbins, k, nch):
    M = (q - 1) * (q - 1)          # column code c: (1, 1 + c // (q-1), 1 + c % (q-1)) in nonzero-element codes
    nth = nb.get_num_threads()
    H = np.zeros((nth, nbins), np.int64)
    fact = np.ones(J + 1, np.int64)
    for t in range(2, J + 1):
        fact[t] = fact[t - 1] * t
    for th in nb.prange(nth):
        codes = np.zeros(J - 1, np.int64)
        px = np.zeros(3 + J, np.int64)
        py = np.zeros(3 + J, np.int64)
        pz = np.zeros(3 + J, np.int64)
        for c0 in range(k + th * nch, M, nth * nch):
            for t in range(J - 1):
                codes[t] = c0
            while True:
                px[0], py[0], pz[0] = 1, 0, 0
                px[1], py[1], pz[1] = 0, 1, 0
                px[2], py[2], pz[2] = 0, 0, 1
                px[3], py[3], pz[3] = 1, 1, 1
                npts = 4
                w = fact[J - 1]
                run = 1
                for t in range(J - 1):
                    if t > 0 and codes[t] == codes[t - 1]:
                        run += 1
                    else:
                        if t > 0:
                            w //= fact[run]
                        run = 1
                    x = 1 + codes[t] // (q - 1)
                    y = 1 + codes[t] % (q - 1)
                    if (x == 1 and y == 1) or (t > 0 and codes[t] == codes[t - 1]):
                        continue      # equal to u or to the previous column: a parallel element
                    px[npts], py[npts], pz[npts] = 1, x, y
                    npts += 1
                w //= fact[run]
                H[th, beta_points(px, py, pz, npts, add, mul, neg)] += w
                t = J - 2               # next nondecreasing tuple with codes[0] fixed
                while t >= 1 and codes[t] == M - 1:
                    t -= 1
                if t < 1:
                    break
                codes[t] += 1
                for u in range(t + 1, J - 1):
                    codes[u] = codes[t]
    return H.sum(axis=0)


def count(J, q, partial=None, nch=64, log=print):
    """dict s -> N_s(q).  If `partial` (a path) is given, progress is checkpointed there after every chunk."""
    add, mul = gf_tables(q)
    neg = np.array([int(np.where(add[a] == 0)[0][0]) for a in range(q)], np.int64)
    nbins = comb(J + 1, 2) + 2
    state = {"nch": nch, "done": [], "h": [0] * nbins}
    if partial is not None and Path(partial).exists():
        state = json.loads(Path(partial).read_text())
        assert state["nch"] == nch
    t0 = time.time()
    for k in range(nch):
        if k in state["done"]:
            continue
        h = _count_chunk(J, q, add, mul, neg, nbins, k, nch)
        state["h"] = [int(a + b) for a, b in zip(state["h"], h)]
        state["done"].append(k)
        if partial is not None:
            Path(partial).write_text(json.dumps(state))
        if nch > 1 and len(state["done"]) % 16 == 0:
            log(f"  3x{J} q = {q}: {len(state['done'])}/{nch} chunks, {(time.time() - t0) / 60:.1f} min")
    assert sum(state["h"]) == (q - 1) ** (2 * (J - 1))
    return {s: c for s, c in enumerate(state["h"]) if c}
