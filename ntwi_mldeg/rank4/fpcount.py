"""#X(M)(F_p) for a simple rank-4 matroid M, by backtracking over P^3(F_p), using only M.

The frame (five elements, no four on a plane) is fixed at e1..e4, (1,1,1,1).  The other elements are placed in a
greedy order.  For each, the planes of M through it that contain three placed non-collinear elements, and the
lines of M through it that contain two placed elements (as the planes through such a line and one further placed
element), give linear conditions; the candidates are the F_p-points of their common kernel.  A candidate is
accepted iff for every triple i < j < k of placed elements, det(P_i, P_j, P_k, x) = 0 exactly when {i, j, k, x} is
a non-basis of M; since a simple rank-4 matroid is determined by its bases, the count is exactly #X(M)(F_p).
"""
import itertools

import numpy as np
from numba import njit

from . import recursion as m4


def setup(M):
    n = M.n
    rk = lambda S: M.rank(sum(1 << i for i in set(S)))  # noqa: E731  (set: an index may repeat)
    frame = next(F for F in itertools.combinations(range(n), 5)
                 if all(rk(list(q)) == 4 for q in itertools.combinations(F, 4)))
    order = list(frame)
    rest = [v for v in range(n) if v not in frame]
    gens = []
    while rest:
        best = None
        for v in rest:
            g = []
            for H in M.planes:
                if H >> v & 1:
                    pts = [a for a in m4.bits(H) if a in order]
                    for t in itertools.combinations(pts, 3):
                        if rk(list(t)) == 3:
                            g.append(t)
                            break
            for L in M.lines:
                if L >> v & 1:
                    pts = [a for a in m4.bits(L) if a in order]
                    if len(pts) >= 2:
                        p, q = pts[:2]
                        for r in order:
                            if rk([p, q, r]) == 3:
                                g.append((p, q, r))
            # crude rank estimate of the constraints: distinct planes
            key = (len(set(g)), -v)
            if best is None or key > best[0]:
                best = (key, v, g)
        _, v, g = best
        order.append(v)
        rest.remove(v)
        gens.append(sorted(set(g)))
    pos = {v: i for i, v in enumerate(order)}
    dep = np.zeros((n, n, n, n), dtype=np.bool_)
    for q in itertools.combinations(range(n), 4):
        if rk(list(q)) < 4:
            for a, b, c, d in itertools.permutations([pos[x] for x in q]):
                dep[a, b, c, d] = True
    G = np.zeros((n, 64, 3), dtype=np.int64)
    NG = np.zeros(n, dtype=np.int64)
    for s, g in enumerate(gens, start=5):
        g = g[:64]
        NG[s] = len(g)
        for k, t in enumerate(g):
            G[s, k] = [pos[x] for x in t]
    return dep, G, NG, order


@njit(cache=True)
def inv_mod(a, p):
    r, e, b = 1, p - 2, a % p
    while e > 0:
        if e & 1:
            r = r * b % p
        b = b * b % p
        e >>= 1
    return r


@njit(cache=True)
def normal(a, b, c, out, p):
    # out . x = det(a, b, c, x)
    for i in range(4):
        idx = np.empty(3, dtype=np.int64)
        k = 0
        for j in range(4):
            if j != i:
                idx[k] = j
                k += 1
        m00, m01, m02 = a[idx[0]], b[idx[0]], c[idx[0]]
        m10, m11, m12 = a[idx[1]], b[idx[1]], c[idx[1]]
        m20, m21, m22 = a[idx[2]], b[idx[2]], c[idx[2]]
        d = (m00 * (m11 * m22 - m12 * m21) - m01 * (m10 * m22 - m12 * m20) + m02 * (m10 * m21 - m11 * m20)) % p
        sgn = 1 if (i + 3) % 2 == 0 else -1
        out[i] = (sgn * d) % p


@njit(cache=True)
def kernel(C, k, p, basis):
    """C: k x 4 rows; returns dimension d and a basis (d x 4) of the kernel mod p."""
    A = C[:k].copy() % p
    piv = np.full(4, -1, dtype=np.int64)
    r = 0
    for col in range(4):
        sel = -1
        for i in range(r, k):
            if A[i, col] % p != 0:
                sel = i
                break
        if sel < 0:
            continue
        for j in range(4):
            A[r, j], A[sel, j] = A[sel, j], A[r, j]
        iv = inv_mod(A[r, col], p)
        for j in range(4):
            A[r, j] = A[r, j] * iv % p
        for i in range(k):
            if i != r and A[i, col] != 0:
                f = A[i, col]
                for j in range(4):
                    A[i, j] = (A[i, j] - f * A[r, j]) % p
        piv[col] = r
        r += 1
        if r == k:
            break
    d = 0
    for col in range(4):
        if piv[col] < 0:
            for j in range(4):
                basis[d, j] = 0
            basis[d, col] = 1
            for c2 in range(4):
                if piv[c2] >= 0:
                    basis[d, c2] = (-A[piv[c2], col]) % p
            d += 1
    return d


@njit(cache=True)
def count(dep, G, NG, p):
    n = dep.shape[0]
    P = np.zeros((n, 4), dtype=np.int64)
    for i in range(4):
        P[i, i] = 1
    for i in range(4):
        P[4, i] = 1
    NRM = np.zeros((n, n, n, 4), dtype=np.int64)
    tmp = np.zeros(4, dtype=np.int64)
    for i in range(5):
        for j in range(i + 1, 5):
            for k in range(j + 1, 5):
                normal(P[i], P[j], P[k], tmp, p)
                NRM[i, j, k] = tmp
    if n == 5:
        return 1
    basis = np.zeros((n, 4, 4), dtype=np.int64)
    dim = np.zeros(n, dtype=np.int64)
    size = np.zeros(n, dtype=np.int64)
    idx = np.zeros(n, dtype=np.int64)
    C = np.zeros((64, 4), dtype=np.int64)
    x = np.zeros(4, dtype=np.int64)
    total = 0
    s = 5
    idx[s] = -1
    while s >= 5:
        idx[s] += 1
        if idx[s] == 0:
            k = NG[s]
            for g in range(k):
                normal(P[G[s, g, 0]], P[G[s, g, 1]], P[G[s, g, 2]], C[g], p)
            d = kernel(C, k, p, basis[s])
            dim[s] = d
            tot = 0
            pw = 1
            for _ in range(d):
                tot += pw
                pw *= p
            size[s] = tot          # (p^d - 1)/(p - 1) projective points
        if idx[s] >= size[s]:
            s -= 1
            continue
        # decode the idx-th projective point of the kernel: leading free coordinate = 1
        c = idx[s]
        d = dim[s]
        lead = 0
        block = 1
        for _ in range(d - 1):
            block *= p
        while c >= block:
            c -= block
            lead += 1
            block //= p
        for j in range(4):
            x[j] = basis[s, lead, j]
        for t in range(lead + 1, d):
            coef = c % p
            c //= p
            for j in range(4):
                x[j] = (x[j] + coef * basis[s, t, j]) % p
        # normalize
        nz = -1
        for j in range(4):
            if x[j] % p != 0:
                nz = j
                break
        if nz < 0:
            continue
        iv = inv_mod(x[nz], p)
        for j in range(4):
            x[j] = x[j] * iv % p
        ok = True
        for i in range(s):
            for j in range(i + 1, s):
                for k in range(j + 1, s):
                    v = (NRM[i, j, k, 0] * x[0] + NRM[i, j, k, 1] * x[1] + NRM[i, j, k, 2] * x[2]
                         + NRM[i, j, k, 3] * x[3]) % p
                    if (v == 0) != dep[i, j, k, s]:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if not ok:
            continue
        for j in range(4):
            P[s, j] = x[j]
        if s == n - 1:
            total += 1
            continue
        for i in range(s):
            for j in range(i + 1, s):
                normal(P[i], P[j], P[s], tmp, p)
                NRM[i, j, s] = tmp
        s += 1
        idx[s] = -1
    return total


def primes(lo, hi):
    return [q for q in range(lo, hi + 1) if q > 1 and all(q % d for d in range(2, int(q ** 0.5) + 1))]
