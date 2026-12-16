"""Section 7.3: the weights W_{3,J}, J = 5, 6, 7 (and the computed W_{3,8}), from Euler characteristics of rank-three
matroid strata.

    recursion    the deletion recursion (Lemma 7.5, Proposition 7.6) and the sum over strata (8), (9) giving V_m
    bases        the base cases: the 12 of Table 5, the 151 on ten elements (data/base_cases_10.json), and the 16234
                 on eleven elements (data/base_cases_11.json)
    param        chi of a base case with at most two parameters and one equation, by projection to a line
                 (special fibres over number fields: nf)
    general      chi of any constructible set {E = 0, U != 0} in C^k, by projection with branching
    fpcount      #X(M)(F_p) by backtracking over P^2(F_p), from the lines of M alone (Appendix A.3)
    pointcounts  chi of every base case read off from the stored point counts (Appendix A.3)
"""
import multiprocessing
import random
import signal
from collections import defaultdict

from ..weights import stirling2, stored_V, weights
from . import bases as B
from . import param
from . import recursion as S

_STATE = {}


def strata(from_scratch=False, check=None, log=print, procs=24, eleven=False):
    """The recursion, with the base values registered: the 12 of Table 5 computed now, the 151 on ten elements
    recomputed if from_scratch (hours) and otherwise read from data/base_cases_10.json, and, if eleven, the 16234 on
    eleven elements read from data/base_cases_11.json.  Cached per process."""
    if "st" in _STATE and not from_scratch and (_STATE["eleven"] or not eleven):
        return _STATE["st"]
    S.BASE.clear()
    for name, n, lines, v in B.SMALL:
        c = B.solve(n, lines, method="param")
        if check:
            check(f"Table 5: chi(X(M)) = {v} for {name}", c == v, str(c))
        S.register_base(name, n, lines, c)
    ten = B.ten()
    values = recompute_ten(check, log, procs) if from_scratch else [b["chi"] for b in ten]
    for i, (b, v) in enumerate(zip(ten, values)):
        S.register_base(f"B10_{i}", b["n"], b["lines"], v)
    if eleven:
        for i, b in enumerate(B.eleven()):
            S.register_base(f"B11_{i}", b["n"], b["lines"], b["chi"])
    _STATE["st"] = S.Strata()
    _STATE["eleven"] = eleven
    _STATE["V"] = {}
    return _STATE["st"]


def V(mmax, log=print):
    """V_m(s) for m <= mmax (cached)."""
    st = strata(log=log, eleven=mmax >= 8)
    if max(_STATE["V"], default=0) < mmax:
        _STATE["V"] = S.V(st, mmax, log=log)
    return _STATE["V"]


def W_from_V(Vs, J):
    """W_{3,J}(s) = sum_m S(J, m) V_m(s)  (equation (8))."""
    W = defaultdict(int)
    for m in range(1, J + 1):
        for s, v in Vs[m].items():
            W[s] += stirling2(J, m) * v
    return {s: w for s, w in sorted(W.items()) if w}


def verify(check, log=print, jmax=7, from_scratch=False, procs=24):
    """Propositions 7.7, 7.8 (jmax >= 6) and 7.9 (jmax >= 7): the weights W_{3,J}, J <= jmax, by the recursion;
    jmax = 8 also recomputes the computed weights W_{3,8} from the eleven-element base values."""
    st = strata(from_scratch, check, log, procs, eleven=jmax >= 8)
    Vs = V(jmax, log)
    for J in range(5, jmax + 1):
        stmt = {5: "Proposition 7.7", 6: "Proposition 7.8", 7: "Proposition 7.9", 8: "W_3,8 (computed)"}[J]
        check(f"{stmt}: W_3,{J} as in data/weights.json", W_from_V(Vs, J) == weights(3, J)[0])
        if J >= 6:
            check(f"{'Table ' + str(J) if J <= 7 else 'data/weights.json'}: V_{J} as stored", Vs[J] == stored_V(3, J))
    if jmax >= 6:
        big = [st.chi(9, frozenset(frozenset(L) for L in lines))
               for lines in ([], [[0, 1, 2]], [[0, 1, 2], [0, 3, 4]], [[0, 1, 2], [3, 4, 5]])]
        check("Proposition 7.8: chi(X(M)) = 74570400, -6750000, 730656, 565704 for nine points with no line, one "
              "three-point line, two meeting, two disjoint", big == [74570400, -6750000, 730656, 565704], str(big))


def recompute_ten(check, log, procs):
    """Section 7.3: the 151 ten-element base values, and for the eleven computed by the general method a second
    computation from a different frame."""
    ten = B.ten()
    jobs = [(i, b["n"], b["lines"], b["method"], 0) for i, b in enumerate(ten)]
    jobs += [(i, b["n"], b["lines"], "general", 1) for i, b in enumerate(ten) if b["method"] == "general"]
    jobs.sort(key=lambda j: -ten[j[0]]["params"])  # the slow three-parameter cases first
    res = {}
    with multiprocessing.get_context("fork").Pool(procs) as pool:
        for i, choice, v in pool.imap_unordered(_solve_job, jobs):
            res[i, choice] = v
            log(f"  base case {i}{' (second frame)' if choice else ''}: chi = {v}")
    if check:
        check("Section 7.3: the 151 ten-element base values, recomputed, equal data/base_cases_10.json",
              all(res[i, 0] == b["chi"] for i, b in enumerate(ten)))
        check("Section 7.3: the eleven computed by the general method agree with a second frame",
              all(res[i, 1] == res[i, 0] for i, b in enumerate(ten) if b["method"] == "general"))
    return [res[i, 0] for i in range(len(ten))]


def _solve_job(job):
    i, n, lines, method, choice = job
    return i, choice, B.solve(n, lines, choice=choice, method=method)


# ---- independent checks ------------------------------------------------------------------------------------------
def check_solvers(check, log=print):
    """Section 7.3: each base case of Table 5 by both solvers (param and general)."""
    for name, n, lines, v in B.SMALL:
        a, b = B.solve(n, lines, method="param"), B.solve(n, lines, method="general")
        check(f"Section 7.3: {name} by both solvers: chi = {v}", a == b == v, f"{a}, {b}")


def check_recursion_small(check, log=print):
    """Section 7.4: the recursion also gives W_{3,3} and W_{3,4}, which Propositions 7.1 and 7.4 prove differently."""
    Vs = V(4, log)
    check("Section 7.4: the recursion gives W_3,3 and W_3,4",
          W_from_V(Vs, 3) == weights(3, 3)[0] and W_from_V(Vs, 4) == weights(3, 4)[0])


class _Timeout(Exception):
    pass


def check_direct(check, log=print, count=150):
    """Section 7.3: on strata with at most two parameters met by the recursion, the direct computation from a
    parametrization agrees with the recursion."""
    st = strata(log=log)
    V(6, log)
    seen = []
    for lst in st.memo.d.values():
        for G, v in lst:
            pts = [x for x in G if x[0] == "p"]
            lines = [sorted(p[1] for p in G[x]) for x in G if x[0] == "l"]
            seen.append((len(pts), lines, v))
    random.seed(1)
    random.shuffle(seen)

    def alarm(*a):
        raise _Timeout

    signal.signal(signal.SIGALRM, alarm)
    ok, bad = 0, []
    for n, lines, v in seen:
        if n < 6:
            continue
        best = param.setup(n, lines)[1]
        if best is None or best[2] > 2:
            continue
        signal.alarm(60)
        try:
            c = param.chi(n, lines, verbose=False)
        except (NotImplementedError, _Timeout):
            continue
        finally:
            signal.alarm(0)
        if c == v:
            ok += 1
        else:
            bad.append((n, lines, v, c))
        if ok + len(bad) >= count:
            break
    check(f"Section 7.3: the direct computation agrees with the recursion on {ok + len(bad)} strata", not bad,
          str(bad[:2]))


def check_degree0(check, entries, log=print):
    """Section 7.4: chi(X(M)) for the nine strata listed with degree 0 in the dataset of Agostini et al."""
    st = strata(log=log)
    got = {e["number"]: st.chi(e["n"], frozenset(frozenset(L) for L in e["lines"])) for e in entries}
    check("Section 7.4: chi(X(M)) = 96, -938, -1312, -3, -2, -5, -40, -39, 18 for the nine strata on nine "
          "elements listed with degree 0", all(got[e["number"]] == e["chi"] for e in entries), str(got))
