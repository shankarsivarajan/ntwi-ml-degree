"""Point counts N_s(p) = #{A in T_{I,J}(F_p) : beta(M_A) = s} over a prime field (Appendix A.1).

A runs over the I x J matrices over F_p with nonzero entries and first row and column equal to 1, and
beta(M_A) = sum over row sets R and column sets S of (-1)^(|R|+|S|) rank A[R, S], Crapo's beta invariant of the
matroid of [Id | A] expressed through the ranks of the submatrices of A.  Parallel over the matrices (numba).
"""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def rank_mod(M, p, inv):
    M = M.copy(); r = 0; nr, nc = M.shape
    for c in range(nc):
        piv = -1
        for i in range(r, nr):
            if M[i, c] % p != 0:
                piv = i; break
        if piv < 0: continue
        for k in range(nc):
            t = M[r, k]; M[r, k] = M[piv, k]; M[piv, k] = t
        iv = inv[M[r, c] % p]
        for i in range(nr):
            if i != r and M[i, c] % p != 0:
                f = (M[i, c] * iv) % p
                for k in range(nc):
                    M[i, k] = (M[i, k] - f * M[r, k]) % p
        r += 1
        if r == nr: break
    return r


@nb.njit(parallel=True)
def histogram(I, J, p, Rs, Ss, signs, offset, nbins):
    inv = np.zeros(p, np.int64)
    for a in range(1, p):
        x = 1; e = p - 2; b = a
        while e:
            if e & 1: x = (x * b) % p
            b = (b * b) % p; e >>= 1
        inv[a] = x
    nfree = (I - 1) * (J - 1)
    total = (p - 1) ** nfree
    nthreads = nb.get_num_threads()
    H = np.zeros((nthreads, nbins), np.int64)
    chunk = (total + nthreads - 1) // nthreads
    for th in nb.prange(nthreads):
        A = np.ones((I, J), np.int64)
        lo = th * chunk; hi = min(total, lo + chunk)
        for idx in range(lo, hi):
            t = idx
            for i in range(1, I):
                for j in range(1, J):
                    A[i, j] = 1 + t % (p - 1); t //= (p - 1)
            sig = 0
            for q in range(Rs.shape[0]):
                nr = Rs[q].sum(); ns = Ss[q].sum()
                sub = np.zeros((nr, ns), np.int64)
                ii = 0
                for i in range(I):
                    if Rs[q, i]:
                        jj = 0
                        for j in range(J):
                            if Ss[q, j]:
                                sub[ii, jj] = A[i, j]; jj += 1
                        ii += 1
                sig += signs[q] * rank_mod(sub, p, inv)
            H[th, sig + offset] += 1
    return H.sum(axis=0)


def count(I, J, p):
    """dict s -> N_s(p) = #{A in T_{I,J}(F_p) : beta(M_A) = s}, beta computed from ranks of submatrices over F_p."""
    Rs, Ss, signs, const = [], [], [], 0
    for rm in range(1, 2**I):
        for sm in range(1, 2**J):
            R = [(rm >> i) & 1 for i in range(I)]
            S = [(sm >> j) & 1 for j in range(J)]
            sg = (-1) ** (sum(R) + sum(S))
            if sum(R) == 1 or sum(S) == 1:
                const += sg  # a 1 x k or k x 1 submatrix with nonzero entries has rank 1
            else:
                Rs.append(R)
                Ss.append(S)
                signs.append(sg)
    Rs = np.array(Rs, np.int64).reshape(-1, I)
    Ss = np.array(Ss, np.int64).reshape(-1, J)
    signs = np.array(signs, np.int64)
    bound = int(np.abs(signs).sum()) * min(I, J) + abs(const)
    h = histogram(I, J, p, Rs, Ss, signs, bound, 2 * bound + 1)
    return {s - bound + const: int(c) for s, c in enumerate(h) if c}


