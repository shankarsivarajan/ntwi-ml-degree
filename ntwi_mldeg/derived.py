"""The statements of the paper that follow from the weights by arithmetic, and the consistency checks it lists.

verify_formulas  every printed number computed from the weights: Table 3, formulas (4)-(6) and (10), the degrees
                 in Propositions 6.1, 7.8, 7.9, 8.4, the relation (8) between Tables 6, 7, 9 and the weights,
                 Proposition 6.2, Corollaries 7.11 and 8.6, the formulas and values of Section 7.7, and the
                 evidence for Conjecture 9.1 stated in Section 9
check_consistency  the checks of Sections 7.1, 7.4, 7.5, 8.2 that need no computation beyond the weights:
                 symmetry of Table 3, the values for K = 1 and K = 2, sum_s W(s) = 0, sum_s V_m(s) = (-1)^(m-1) (m-1)!
"""
from math import comb, factorial

from .weights import mldeg, mldeg_from, stirling2, stored_V, weights

S = stirling2
FORMATS = [(3, 3), (3, 4), (3, 5), (3, 6), (3, 7), (4, 4)]

TABLE3 = {  # rows I x J x K, K = 2..7
    (3, 3): [31, 511, 5755, 52711, 426811, 3192631],
    (3, 4): [115, 5755, 172951, 3797491, 68382295, 1078502755],
    (3, 5): [391, 52711, 3797491, 183308911, 6785333491, 209126347711],
    (3, 6): [1267, 426811, 68382295, 6785333491, 486261533527, 27692462846371],
    (3, 7): [3991, 3192631, 1078502755, 209126347711, 27692462846371, 2790121140243151],
    (4, 4): [675, 172951, 21353871, 1705024111, 101323813695, 4889010715471],
}
# coefficients of s^K, from the largest s down, in (4), (5), (6), (10)
FORMULAS = {
    (3, 3): ("(4)", [26, -60, 36, 6, -9, 1]),
    (3, 4): ("(5)", [1272, -4224, 4878, -2088, 252, -288, 204, 14, -21, 1]),
    (3, 5): ("(6)", [188112, -849600, 1506240, -1286040, 487440, 480, -88440, 63180, -23040, 1610, -708, 780, 30,
                     -45, 1]),
    (3, 6): ("(10)", [74570400, -438750000, 1082211840, -1432087920, 1062738000, -392337360, 15302880, 31727520,
                      7858080, -17962320, 7459920, -149520, -957480, 533070, -168120, 8220, 360, 2460, 62, -93, 1]),
}


def W(I, J):
    return weights(I, J)[0]


def U3(m, s):
    """U_{3,m}(s), by inverting W_{3,J}(s) = sum_{l, m} S(3, l) S(J, m) U_{l,m}(s) (Proposition 6.2) for J <= 7."""
    def U2(b):
        return (-1) ** (b - 1) * factorial(b - 1) if b == s and b >= 2 else 0
    known = {}
    for J in range(1, m + 1):
        w = (1 if s == 1 else 0) if J == 1 else W(3, J).get(s, 0)
        rest = (1 if s == 1 else 0) + sum(S(J, b) * S(3, 2) * U2(b) for b in range(1, J + 1))
        rest += sum(S(J, b) * known[b] for b in range(1, J))
        known[J] = w - rest
    return known[m]


def persistence(I, J):
    """The largest d such that W_{I,J}(s_max - d') has sign (-1)^((I-1)(J-1) + d') for all d' <= d."""
    Wv, smax, d = W(I, J), comb(I + J - 2, I - 1), 0
    while smax - d >= 1 and Wv.get(smax - d, 0) * (-1) ** ((I - 1) * (J - 1) + d) > 0:
        d += 1
    return d - 1


def verify_formulas(check, log=print):
    # Table 3 and the formulas
    got = {f: [mldeg_from(W(*f), *f, K) for K in range(2, 8)] for f in FORMATS}
    check("Table 3: all six rows, K = 2..7", got == TABLE3)
    for f, (eq, coeffs) in FORMULAS.items():
        sign = (-1) ** ((f[0] - 1) * (f[1] - 1))
        smax = comb(f[0] + f[1] - 2, f[0] - 1)
        check(f"Formula {eq}: the coefficients of mldeg({f[0]} x {f[1]} x K)",
              [sign * W(*f).get(s, 0) for s in range(smax, 0, -1)] == coeffs)
    check("Proposition 7.9: mldeg(3 x 7 x 7) = 2790121140243151 and mldeg(3 x 7 x 8) = 229552248604148275",
          mldeg(3, 7, 7)[0] == 2790121140243151 and mldeg(3, 7, 8)[0] == 229552248604148275)
    check("Proposition 8.4: mldeg(4 x 4 x 4) = 21353871", mldeg(4, 4, 4)[0] == 21353871)
    check("Propositions 7.1-7.9, 8.4: the weights are nonzero exactly for 1 <= s <= binom(I+J-2, I-1)",
          all(set(W(*f)) == set(range(1, comb(f[0] + f[1] - 2, f[0] - 1) + 1)) for f in FORMATS))
    lead = {f: (-1) ** ((f[0] - 1) * (f[1] - 1)) * W(*f)[comb(f[0] + f[1] - 2, f[0] - 1)] for f in [(3, 2)] + FORMATS}
    check("Section 6.1: the leading coefficients mldeg X(3, 5..10) = 2, 26, 1272, 188112, 74570400, 73015788960 and "
          "mldeg X(4, 8) = 5211816",
          [lead[f] for f in [(3, 2)] + FORMATS] == [2, 26, 1272, 188112, 74570400, 73015788960, 5211816])
    # Tables 6, 7, 9 and relation (8)
    V3 = _V3_inverted(5)
    V3[6], V3[7] = stored_V(3, 6), stored_V(3, 7)
    check("Tables 6 and 7: W_3,6 and W_3,7 = sum_m S(J, m) V_m (8), with V_m, m <= 5, from W_3,m",
          all(_from_V(V3, J) == W(3, J) for J in (6, 7)))
    V4 = {1: {1: 1}, 2: {2: -7, 3: 12, 4: -6}, 3: stored_V(4, 3), 4: stored_V(4, 4)}
    check("Table 10: W_4,4 = sum_m S(4, m) V^(4)_m with V^(4)_1, V^(4)_2, V^(4)_3 as in the caption",
          _from_V(V4, 4) == W(4, 4))
    # Proposition 6.2 and Corollaries 7.11, 8.6
    pairs = [(2, J) for J in range(2, 10)] + FORMATS
    check("Proposition 6.2: W_I,J(1) = 1 and W_I,J(2) = -S(I,2) S(J,2) for all known weights",
          all(W(I, J)[1] == 1 and W(I, J)[2] == -S(I, 2) * S(J, 2) for I, J in pairs))
    check("Corollary 7.11: W_I,J(3) = 2 S(I,2) S(J,3) + 2 S(I,3) S(J,2) - 6 S(I,3) S(J,3) for all known weights",
          all(W(I, J).get(3, 0) == 2 * S(I, 2) * S(J, 3) + 2 * S(I, 3) * S(J, 2) - 6 * S(I, 3) * S(J, 3)
              for I, J in pairs))
    u44 = W(4, 4)[4] - (2 * 7 * (-6) + 36 * 6**2 + 2 * 6 * 6)
    w4 = all(36 * S(I, 3) * S(J, 3) - 6 * (S(I, 2) * S(J, 4) + S(I, 4) * S(J, 2))
             + 6 * (S(I, 3) * S(J, 4) + S(I, 4) * S(J, 3)) - 72 * S(I, 4) * S(J, 4) == W(I, J).get(4, 0)
             for I, J in pairs)
    check("Corollary 8.6: U_4,4(4) = -72, and the formula for W_I,J(4) holds for all known weights", u44 == -72 and w4)
    # Section 7.7
    f = {4: {3: 36, 4: -12}, 5: {3: -60, 4: 72, 5: 72}, 6: {3: 26, 4: 96, 6: -360}, 7: {4: -2088, 5: -2160, 7: 2160}}
    check("Section 7.7: the formulas for W_3,J(4), ..., W_3,J(7), for J = 2..7",
          all(sum(c * S(J, m) for m, c in f[s].items()) == W(3, J).get(s, 0) for s in f for J in range(2, 8)))
    check("Section 7.7: U_3,4(4) = 6; U_3,5(s) = 0 for s <= 6, U_3,6(s) = 0 for s <= 8, U_3,7(s) = 0 for s <= 10; "
          "U_3,5(7), U_3,6(9), U_3,7(11) nonzero",
          U3(4, 4) == 6 and all(U3(5, s) == 0 for s in range(1, 7)) and all(U3(6, s) == 0 for s in range(1, 9))
          and all(U3(7, s) == 0 for s in range(1, 11)) and all(U3(m, s) != 0 for m, s in ((5, 7), (6, 9), (7, 11))))
    check("Section 6.2: sum_s U_3,m(s) = (-1)^(m+2) 2 (m-1)! for m = 2..7",
          all(sum(U3(m, s) for s in range(1, 29)) == (-1) ** (m + 2) * 2 * factorial(m - 1) for m in range(2, 8)))
    # Section 9
    check("Section 9, Conjecture 9.1(a): every weight in range is nonzero, for the known formats",
          all(W(I, J).get(s, 0) != 0 for I, J in pairs for s in range(1, comb(I + J - 2, I - 1) + 1)))
    per = {f: persistence(*f) for f in FORMATS}
    check("Section 9, Conjecture 9.1(c): the alternation at the top persists up to d = 6, 4, 6, 7 for 3 x 4..7 and "
          "d = 7 for 4 x 4, and fails at d = 3 for 3 x 3",
          [per[f] for f in FORMATS] == [2, 6, 4, 6, 7, 7], str(per))


def _V3_inverted(mmax):
    """V_m for m <= mmax from W_{3,m} = sum_k S(m, k) V_k (8), solved for V_m (W_{3,1} = {1: 1}, W_{3,2} = W_{2,3})."""
    V = {}
    for m in range(1, mmax + 1):
        Wm = {1: 1} if m == 1 else W(3, m)
        V[m] = {s: Wm.get(s, 0) - sum(S(m, k) * V[k].get(s, 0) for k in range(1, m)) for s in range(1, 30)}
        V[m] = {s: v for s, v in V[m].items() if v}
    return V


def _from_V(Vs, J):
    out = {}
    for m in range(1, J + 1):
        for s, v in Vs[m].items():
            out[s] = out.get(s, 0) + S(J, m) * v
    return {s: w for s, w in sorted(out.items()) if w}


def check_consistency(check, log=print):
    check("Section 7: Table 3 is symmetric, mldeg(I x J x K) = mldeg(I x K x J), whenever both sides are known",
          all(mldeg_from(W(*f), *f, K) == _sym(f, K) for f in FORMATS for K in range(2, 8) if _sym(f, K) is not None))
    check("Section 7: for K = 1 every formula gives 1, the saturated model",
          all(mldeg_from(W(*f), *f, 1) == 1 for f in FORMATS))
    check("Sections 7.4, 8.2: for K = 2 the formulas give the 2 x I x J values of Corollary 5.3",
          all(mldeg_from(W(*f), *f, 2) == mldeg_from(W(2, f[0]), 2, f[0], f[1]) for f in FORMATS))
    check("Section 8.2: the weights sum to 0, the Euler characteristic of the torus T_I,J",
          all(sum(W(*f).values()) == 0 for f in FORMATS))
    check("Sections 7.4, 7.5: sum_s V_m(s) = (-1)^(m-1) (m-1)!, V_m(s) = 0 for s < m, and V_m(m) = 3 (-1)^(m-1) "
          "(m-1)! for m = 6, 7",
          all(sum(stored_V(3, m).values()) == (-1) ** (m - 1) * factorial(m - 1) and min(stored_V(3, m)) == m
              and stored_V(3, m)[m] == 3 * (-1) ** (m - 1) * factorial(m - 1) for m in (6, 7)))


def _sym(f, K):
    """mldeg(I x K x J) computed from W_{I,K} if that is known and differs from W_{I,J}, else None."""
    I, J = f
    if K == J or weights(I, K) is None:
        return None
    return mldeg_from(W(I, K), *sorted((I, K)), J)


def check_38(check, log=print):
    """The checks of the computed weights W_{3,8} against the proved ones (README)."""
    W38 = W(3, 8)
    check("W_3,8: for K = 1 the formula gives 1", mldeg_from(W38, 3, 8, 1) == 1)
    check("W_3,8: for K = 2 it gives the 2 x 3 x 8 value of Corollary 5.3",
          mldeg_from(W38, 3, 8, 2) == mldeg_from(W(2, 3), 2, 3, 8))
    for K in range(3, 8):
        new, old = mldeg_from(W38, 3, 8, K), mldeg_from(W(3, K), 3, K, 8)
        check(f"W_3,8: mldeg(3 x 8 x {K}) = mldeg(3 x {K} x 8) = {old} from W_3,{K}", new == old, f"{new} != {old}")
    check("W_3,8: the weights sum to 0", sum(W38.values()) == 0)
    V8 = stored_V(3, 8)
    check("W_3,8: sum_s V_8(s) = -7!, V_8(s) = 0 for s < 8, V_8(8) = -3 7!",
          sum(V8.values()) == -factorial(7) and min(V8) == 8 and V8[8] == -3 * factorial(7))


def check_45(check, log=print):
    """The checks of the computed weights W_{4,5} against the proved ones (README)."""
    W45 = W(4, 5)
    check("W_4,5: for K = 1 the formula gives 1", mldeg_from(W45, 4, 5, 1) == 1)
    check("W_4,5: for K = 2 it gives the 2 x 4 x 5 value of Corollary 5.3",
          mldeg_from(W45, 4, 5, 2) == mldeg_from(W(2, 4), 2, 4, 5))
    for K, (p, q) in ((3, (3, 4)), (3, (3, 5)), (4, (4, 4))):
        r = 4 + 5 + K - p - q
        new, old = mldeg_from(W45, 4, 5, K), mldeg_from(W(p, q), p, q, r)
        check(f"W_4,5: mldeg(4 x 5 x {K}) = mldeg({p} x {q} x {r}) = {old} from W_{p},{q}", new == old, f"{new} != {old}")
    check("W_4,5: the weights sum to 0", sum(W45.values()) == 0)
    V5 = stored_V(4, 5)
    check("W_4,5: sum_s V^(4)_5(s) = 4!", sum(V5.values()) == factorial(4))
