"""Univariate polynomial arithmetic over the number field Q[x]/(h), h irreducible, with python-flint.
Elements are fmpq_poly reduced mod h; a polynomial in y is a list of elements, highest degree first."""
import flint
import sympy as sp


def to_fmpq(expr, x):
    expr = sp.expand(expr)
    if expr == 0:
        return flint.fmpq_poly([])
    c = sp.Poly(expr, x).all_coeffs()[::-1]
    return flint.fmpq_poly([flint.fmpq(int(sp.Rational(a).p), int(sp.Rational(a).q)) for a in c])


class NF:
    def __init__(self, h_expr, x):
        self.h = to_fmpq(h_expr, x)
        self.x = x

    def red(self, a):
        return a % self.h

    def inv(self, a):
        g, s, t = a.xgcd(self.h)      # s a + t h = g (a constant for irreducible h, a != 0 mod h)
        assert g.degree() == 0, "not invertible"
        return self.red(s / g[0])

    def poly(self, expr, y):
        """f(x, y) -> list of coefficients in y over the field, highest first, leading zeros stripped."""
        expr = sp.expand(expr)
        if expr == 0:
            return []
        cs = [self.red(to_fmpq(c, self.x)) for c in sp.Poly(expr, y).all_coeffs()]
        return self.strip(cs)

    @staticmethod
    def strip(cs):
        i = 0
        while i < len(cs) and cs[i] == 0:
            i += 1
        return cs[i:]

    def deriv(self, P):
        d = len(P) - 1
        return self.strip([self.red(c * (d - i)) for i, c in enumerate(P[:-1])])

    def rem(self, A, B):
        A = list(A)
        inv = self.inv(B[0])
        while len(A) >= len(B) and A:
            q = self.red(A[0] * inv)
            for i in range(len(B)):
                A[i] = self.red(A[i] - q * B[i])
            A = self.strip(A[1:]) if A[0] == 0 else self.strip(A)
        return A

    def gcd(self, A, B):
        while B:
            A, B = B, self.rem(A, B)
        return A

    def nroots(self, P):
        """Number of distinct roots in the algebraic closure (P nonzero)."""
        d = len(P) - 1
        if d <= 0:
            return 0
        return d - (len(self.gcd(P, self.deriv(P))) - 1)
