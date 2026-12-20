"""Section 8: the weights W_{4,4} by the rank-four deletion recursion (Lemmas 8.1, 8.2, Proposition 8.3).

    recursion   rank-four matroids, single-element extensions as linear subclasses of planes, the recursion
                (Strata4.chi), and V^(4)_m, the sum over the strata of 4 x m matrices with distinct columns
    param       chi of a base case from a parametrization in P^3, solved by rank3.general
    fpcount     #X(M)(F_p) by backtracking over P^3(F_p), from the matroid alone (Appendix A.4)

Everything here is computed from scratch, the 50 base cases included (data/base_cases_4x4.json lists them, with
their values, for reference and for the checks).
"""
import itertools
import json

from networkx.algorithms.isomorphism import GraphMatcher

from ..rank3.pointcounts import fit
from ..weights import DATA, stirling2, stored_V, weights
from . import fpcount, param
from . import recursion as R

_STATE = {}


def to_m4(b):
    return R.M4(b["n"], [sum(1 << p for p in L) for L in b["lines"]], [sum(1 << p for p in H) for H in b["planes"]])


def from_nonbases(n, nonbases):
    """The simple rank-four matroid on n elements with the given non-bases (4-subsets)."""
    nb = {frozenset(q) for q in nonbases}
    bases = [sum(1 << i for i in q) for q in itertools.combinations(range(n), 4) if frozenset(q) not in nb]

    def rk(m):
        return max(R.pc(m & b) for b in bases)

    def mask(t):
        return sum(1 << i for i in t)
    lines = {sum(1 << i for i in range(n) if rk(mask(t) | 1 << i) == 2)
             for t in itertools.combinations(range(n), 3) if rk(mask(t)) == 2}
    planes = {sum(1 << i for i in range(n) if rk(mask(q) | 1 << i) == 3)
              for q in itertools.combinations(range(n), 4) if rk(mask(q)) == 3}
    return R.M4(n, lines, planes)


def stored_bases():
    return json.loads((DATA / "base_cases_4x4.json").read_text())


def compute(log=print):
    """V^(4)_m for m <= 4 by the recursion, every base case computed when it is met.  Cached per process."""
    if "V" not in _STATE:
        R.BASE.clear()
        found = []

        def solver(M):
            v = param.chi(M)
            found.append((M, v))
            return v
        st = R.Strata4(solver=solver, log=lambda *a: None)
        _STATE["V"] = R.V4(st, 4, log=log)
        _STATE["bases"] = list(found)  # the base cases met by V4 (later calls may add more)
        _STATE["st"] = st
    return _STATE["V"], _STATE["bases"], _STATE["st"]


def W_from_V(Vs, J):
    W = {}
    for m in range(1, J + 1):
        for s, v in Vs[m].items():
            W[s] = W.get(s, 0) + stirling2(J, m) * v
    return {s: w for s, w in sorted(W.items()) if w}


def verify(check, log=print):
    """Proposition 8.4: W_{4,4}, and the 50 base cases of Section 8.1."""
    Vs, found, _ = compute(log)
    check("Proposition 8.4: W_4,4 as in data/weights.json", W_from_V(Vs, 4) == weights(4, 4)[0])
    check("Table 10: V^(4)_3 and V^(4)_4 as printed", Vs[3] == stored_V(4, 3) and Vs[4] == stored_V(4, 4))
    graphs = [(R.graph(to_m4(b)), b["chi"]) for b in stored_bases()]
    match = []
    for M, v in found:
        G = R.graph(M)
        hit = [c for H, c in graphs if GraphMatcher(G, H, node_match=lambda a, b: a["c"] == b["c"]).is_isomorphic()]
        match.append(len(hit) == 1 and hit[0] == v)
    check("Section 8.1 / Table 9: 50 base cases, 19 with chi != 0, as in data/base_cases_4x4.json",
          len(found) == 50 and all(match) and sum(1 for _, v in found if v) == 19, f"{len(found)} base cases")


# ---- independent checks ------------------------------------------------------------------------------------------
def check_symmetry(check, log=print):
    """Section 8.2: the rank-four recursion also gives W_{4,2} = W_{2,4} and W_{4,3} = W_{3,4}."""
    Vs, _, _ = compute(log)
    check("Section 8.2: the rank-four recursion gives W_4,2 = W_2,4 and W_4,3 = W_3,4",
          W_from_V(Vs, 2) == weights(2, 4)[0] and W_from_V(Vs, 3) == weights(3, 4)[0])


def check_second_frame(check, log=print):
    """Section 8.2: every base case from a second parametrization, with a different frame."""
    bad = [i for i, b in enumerate(stored_bases()) if param.chi(to_m4(b), choice=1) != b["chi"]]
    check("Section 8.2: all 50 base cases agree with a second parametrization (different frame)", not bad, str(bad))


def check_counts(check, log=print, recount=False):
    """Appendix A.4: chi of the 50 base cases from their point counts over F_p, p <= 200."""
    stored = stored_bases()
    cnts = json.loads((DATA / "counts_bases4.json").read_text())
    if recount:
        new = {}
        for i, b in enumerate(stored):
            dep, G, NG, _ = fpcount.setup(to_m4(b))
            new[str(i)] = {str(p): int(fpcount.count(dep, G, NG, p)) for p in fpcount.primes(7, 200)}
            log(f"  base case {i} recounted")
        check("Appendix A.4: the recounted point counts equal data/counts_bases4.json", new == cnts)
    mods, ok = [], []
    for i, b in enumerate(stored):
        r = fit({int(p): c for p, c in cnts[str(i)].items()})
        ok.append(r is not None and r[2] == b["chi"])
        mods.append(r and r[0])
    check("Appendix A.4: the point counts of all 50 base cases are quasi-polynomial (modulus 1 in 45 cases, 3 in "
          "four, 5 in one) with value chi at 1", all(ok) and sorted(mods) == [1] * 45 + [3] * 4 + [5],
          str(sorted(mods)))


def check_degree0(check, entries, log=print):
    """Section 8.2: chi(X(M)) for the seven strata of eight points in P^3 listed with degree 0 in the dataset of
    Agostini et al., by the recursion and from their point counts (Appendix A.4)."""
    _, _, st = compute(log)
    got = {e["number"]: st.chi(from_nonbases(e["n"], e["nonbases"])) for e in entries}
    check("Section 8.2: chi(X(M)) = -2, -3, 136, 240, 72, -2, -1 for the seven strata of eight points in P^3 "
          "listed with degree 0", all(got[e["number"]] == e["chi"] for e in entries), str(got))
    ok = []
    for e in entries:
        cnt = {int(p): c for p, c in e["counts"].items()}
        r = next((fit(cnt, D=D) for D in range(3, 7) if fit(cnt, D=D)), None)
        ok.append(r is not None and r[2] == e["chi"])
    check("Appendix A.4: their point counts (p <= 140) are quasi-polynomial with these values at 1", all(ok))
