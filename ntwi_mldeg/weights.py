"""The weights W_{I,J}(s) and the maximum likelihood degrees they give.

By Theorem 2.1,

    mldeg(I x J x K) = (-1)^((I-1)(J-1)) * sum_s W_{I,J}(s) * s^K,

where W_{I,J}(s) is the Euler characteristic of the set of I x J matrices A (first row and column equal to 1, all
entries nonzero) whose matroid M_A has beta invariant s.  The weights known are

    W_{2,J}  for every J            Corollary 5.3 (Brysiewicz-Maraj), computed from the formula
    W_{3,J}  for J = 3, ..., 7      Propositions 7.1, 7.4, 7.7, 7.8, 7.9     stored in data/weights.json
    W_{4,4}                         Proposition 8.4                           stored in data/weights.json
    W_{3,8}                         computed (README, not formally proved)    stored in data/weights.json
    W_{4,5}                         computed (README, not formally proved)    stored in data/weights.json

and W_{J,I} = W_{I,J}.  Since mldeg(I x J x K) is symmetric in I, J, K, a degree is known whenever two of the
three sizes form one of these pairs.  `python -m ntwi_mldeg verify` recomputes the stored weights.
"""
import json
from functools import cache
from math import comb, factorial
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def stirling2(n, k):
    """The Stirling number of the second kind S(n, k)."""
    return sum((-1) ** (k - i) * comb(k, i) * i**n for i in range(k + 1)) // factorial(k)


COMPUTED = set()   # pairs whose weights are computed but not formally proved


@cache
def _stored():
    data = json.loads((DATA / "weights.json").read_text())
    W = {}
    for key, entry in data["W"].items():
        I, J = map(int, key.split(","))
        W[I, J] = ({s: w for s, w in enumerate(entry["weights"], start=1) if w}, entry["statement"])
        if not entry.get("proved", True):
            COMPUTED.add((I, J))
    V = {}
    for key, entry in data["V"].items():
        I, m = map(int, key.split(","))
        V[I, m] = {int(s): v for s, v in entry["weights"].items()}
    return W, V


def weights(I, J):
    """(W, statement): W_{I,J} as a dict s -> W_{I,J}(s) (nonzero values only), and the statement that proves it.
    None if the weights are not known."""
    I, J = sorted((I, J))
    if I < 2:
        raise ValueError("the sizes must be at least 2")
    if I == 2:
        return {s: (-1) ** (s - 1) * factorial(s - 1) * stirling2(J, s) for s in range(1, J + 1)}, "Corollary 5.3"
    return _stored()[0].get((I, J))


def stored_V(I, m):
    """The printed weights V_m(s) of m distinct columns: (3, 6), (3, 7) (Tables 6, 7), (4, 3), (4, 4) (Table 10), and
    the computed (3, 8) and (4, 5)."""
    return _stored()[1][I, m]


def known_pairs():
    """The pairs (I, J), I <= J, with stored weights (W_{2,J} is known for every J in addition)."""
    return sorted(_stored()[0])


def mldeg_from(W, I, J, K):
    """Theorem 2.1 for given weights W = W_{I,J}."""
    return (-1) ** ((I - 1) * (J - 1)) * sum(w * s**K for s, w in W.items())


def mldeg(I, J, K):
    """(degree, (I', J', K'), statement): the maximum likelihood degree of the I x J x K model, computed by
    Theorem 2.1 from W_{I',J'} with K' the remaining size, where {I', J', K'} = {I, J, K}; proved weights are
    preferred to computed ones.  Raises LookupError if no two of the sizes form a pair with known weights."""
    sizes = (I, J, K)
    if min(sizes) < 2:
        raise ValueError("the sizes must be at least 2")
    cands = []
    for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        p, q = sorted((sizes[a], sizes[b]))
        found = weights(p, q)
        if found:
            _stored()
            cands.append(((p, q) in COMPUTED, p, q, sizes[c], found))
    if cands:
        _, p, q, c, (W, statement) = min(cands, key=lambda x: x[0])
        return mldeg_from(W, p, q, c), (p, q, c), statement
    raise LookupError(f"no weights are known for any two of {I}, {J}, {K}; "
                      f"known: W_2,J for every J and " + ", ".join(f"W_{p},{q}" for p, q in known_pairs()))


def formula(I, J):
    """mldeg(I x J x K) as an exponential polynomial in K, as a string."""
    W, _ = weights(I, J)
    sign = (-1) ** ((I - 1) * (J - 1))
    terms = []
    for s in sorted(W, reverse=True):
        c = sign * W[s]
        mag = f"{abs(c)}" if s == 1 else (f"{abs(c)}*{s}^K" if abs(c) != 1 else f"{s}^K")
        terms.append(("- " if c < 0 else "+ ") + mag)
    out = " ".join(terms)
    return out[2:] if out.startswith("+ ") else "-" + out[2:]
