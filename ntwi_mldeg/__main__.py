"""Command line: maximum likelihood degrees, and the verification of the weights they come from.

    python -m ntwi_mldeg I J K           the maximum likelihood degree of the I x J x K model
    python -m ntwi_mldeg I J             mldeg(I x J x K) as a function of K
    python -m ntwi_mldeg table [K1 K2]   the degrees of all formats with known weights, for K = K1..K2 (default 2..7)
    python -m ntwi_mldeg verify [T ...]  recompute the weights by the methods of the proofs (default: all)
    python -m ntwi_mldeg check [T ...]   the independent checks described in the paper (default: all)
    python -m ntwi_mldeg list            the targets of verify and check, with the statements and running times

Options: --from-scratch (verify w37: recompute the 151 ten-element base values, hours), --recount (check counts-*:
recompute the stored point counts, hours), --procs N (parallel jobs for these two, default 24).
"""
import sys
import time

from . import weights as Wt

# target: (statements, running time, function(check, log, opts)); w35-w37 are run by run() itself
VERIFY = {
    "w33": ("Proposition 7.1: W_3,3, by fibering over a column", "seconds",
            lambda c, log, o: _w33().verify(c, log)),
    "w34": ("Proposition 7.4, Lemma 7.2, Table 4: W_3,4, by the column recursion", "3 minutes",
            lambda c, log, o: _w34().verify(c, log)),
    "w35": ("Proposition 7.7, Table 5: W_3,5, by the deletion recursion with the 12 base cases of Table 5",
            "1 minute", None),
    "w36": ("Proposition 7.8, Table 6: W_3,6 and the four strata of nine points", "2 minutes", None),
    "w37": ("Proposition 7.9, Table 7: W_3,7, with the 151 ten-element base values (data/base_cases_10.json; "
            "recomputed with --from-scratch)", "8 minutes", None),
    "w38": ("Computation 7.10, Table 8: W_3,8, by the recursion with the 16234 eleven-element base values of "
            "data/base_cases_11.json", "10 minutes", None),
    "w44": ("Proposition 8.4, Tables 9, 10: W_4,4, by the rank-four recursion, all 50 base cases computed",
            "2 minutes", lambda c, log, o: _rank4().verify(c, log)),
    "formulas": ("Table 3, formulas (4)-(6), (10), Propositions 6.2, 7.8, 7.9, 8.4, Corollaries 7.11, 8.6, "
                 "Section 7.7, Section 9: everything printed that follows from the weights", "seconds",
                 lambda c, log, o: _derived().verify_formulas(c, log)),
}
CHECK = {
    "consistency": ("Sections 7.4, 7.5, 8.2: symmetry of Table 3, K = 1 and K = 2, sums of weights", "seconds",
                    lambda c, log, o: _derived().check_consistency(c, log)),
    "recursion": ("Sections 7.4, 8.2: the rank-three recursion gives W_3,3, W_3,4 and the rank-four recursion "
                  "W_4,2, W_4,3, all proved differently", "2 minutes",
                  lambda c, log, o: (_rank3().check_recursion_small(c, log), _rank4().check_symmetry(c, log))),
    "w38": ("W_3,8: K = 1, 2 and the symmetry mldeg(3 x 8 x K) = mldeg(3 x K x 8) for K = 3..7 against the "
            "proved weights; sum of weights; sum_s V_8(s) = -7!, V_8(s) = 0 for s < 8, V_8(8) = -3 7!", "seconds",
            lambda c, log, o: _derived().check_38(c, log)),
    "w45": ("W_4,5: K = 1, 2 and mldeg(4 x 5 x K) for K = 3, 4 against the proved weights W_3,4, W_3,5, W_4,4; "
            "sum of weights; sum_s V^(4)_5(s) = 4!", "seconds", lambda c, log, o: _derived().check_45(c, log)),
    "bases3": ("Section 7.3: the base cases of Table 5 by both solvers", "1 minute",
               lambda c, log, o: _rank3().check_solvers(c, log)),
    "direct": ("Section 7.3: the direct computation agrees with the recursion on 150 strata", "10 minutes",
               lambda c, log, o: _rank3().check_direct(c, log)),
    "bases4": ("Section 8.2: the 50 rank-four base cases from a second parametrization", "1 minute",
               lambda c, log, o: _rank4().check_second_frame(c, log)),
    "degree0": ("Sections 7.4, 8.2: chi(X(M)) for the strata listed with degree 0 by Agostini et al., and the "
                "point counts of the rank-four ones", "2 minutes", lambda c, log, o: _degree0(c, log)),
    "binary": ("Corollaries 5.2, 5.3: W_2,J from point counts, and the symmetry of mldeg(2 x J x K) "
               "in J and K", "10 seconds", lambda c, log, o: _counts().check_binary(c, log)),
    "example42": ("Example 4.2: the point counts for the line of structural zeros", "10 seconds",
                  lambda c, log, o: _counts().check_example(c, log)),
    "counts34": ("Appendix A.1, Table 12: W_3,4 and W_4,3 from point counts (stored; --recount: 1 hour)", "seconds",
                 lambda c, log, o: _counts().check_34(c, log, o["recount"])),
    "counts35": ("Appendix A.2, Table 13: W_3,5 from point counts, rho(q), the Mobius-Kantor strata (stored; "
                 "--recount: 6 hours on 32 cores)", "1 minute",
                 lambda c, log, o: _counts().check_35(c, log, o["recount"])),
    "counts-bases3": ("Appendix A.3: chi of the 12 + 151 rank-three base cases from point counts (stored; "
                      "--recount: hours)", "1 minute", lambda c, log, o: _pc3(c, log, o)),
    "counts-bases4": ("Appendix A.4: chi of the 50 rank-four base cases from point counts (stored; --recount: "
                      "minutes)", "seconds", lambda c, log, o: _rank4().check_counts(c, log, o["recount"])),
}


def _w33():
    from . import w33
    return w33


def _w34():
    from . import w34
    return w34


def _rank3():
    from . import rank3
    return rank3


def _rank4():
    from . import rank4
    return rank4


def _derived():
    from . import derived
    return derived


def _counts():
    from . import counts
    return counts


def _degree0(c, log):
    import json
    entries = json.loads((Wt.DATA / "strata_degree0.json").read_text())
    _rank3().check_degree0(c, entries["rank3"], log)
    _rank4().check_degree0(c, entries["rank4"], log)


def _pc3(c, log, o):
    from .rank3 import pointcounts
    pointcounts.run(c, log=log, recount_all=o["recount"], procs=o["procs"])


class Report:
    def __init__(self):
        self.results = []

    def check(self, label, ok, detail=""):
        self.results.append(bool(ok))
        print(f"  {'ok  ' if ok else 'FAIL'}  {label}" + ("" if ok or not detail else f"\n        {detail}"),
              flush=True)

    @staticmethod
    def log(msg):
        print(f"        {msg}", flush=True)


def run(kind, names, opts):
    table = VERIFY if kind == "verify" else CHECK
    names = names or list(table)
    unknown = [n for n in names if n not in table]
    if unknown:
        sys.exit(f"unknown {kind} target(s) {', '.join(unknown)}; see `python -m ntwi_mldeg list`")
    rep = Report()
    t0 = time.time()
    rank3_targets = [n for n in names if n in ("w35", "w36", "w37", "w38")] if kind == "verify" else []
    for name in names:
        what, _, fn = table[name]
        print(f"{kind} {name}: {what}", flush=True)
        t = time.time()
        if name in rank3_targets:
            if name != rank3_targets[-1]:
                print("        (done together with the last of w35-w38 requested)")
                continue
            jmax = max(int(n[2]) for n in rank3_targets)
            _rank3().verify(rep.check, rep.log, jmax=jmax, from_scratch=opts["from_scratch"], procs=opts["procs"])
        else:
            fn(rep.check, rep.log, opts)
        print(f"        ({time.time() - t:.0f} s)", flush=True)
    n, ok = len(rep.results), sum(rep.results)
    print(f"{ok}/{n} {'checks' if kind == 'check' else 'statements'} passed ({time.time() - t0:.0f} s)")
    return ok == n


def show_degree(I, J, K):
    try:
        v, (a, b, c), stmt = Wt.mldeg(I, J, K)
    except LookupError as e:
        sys.exit(str(e))
    print(f"mldeg({I} x {J} x {K}) = {v}")
    print(f"  from W_{a},{b} ({stmt}) and Theorem 2.1 with K = {c}")


def show_formula(I, J):
    found = Wt.weights(I, J)
    if not found:
        sys.exit(f"W_{I},{J} is not known; known: W_2,J for every J and "
                 + ", ".join(f"W_{p},{q}" for p, q in Wt.known_pairs()))
    _, stmt = found
    print(f"mldeg({I} x {J} x K) = {Wt.formula(I, J)}")
    print(f"  from W_{min(I, J)},{max(I, J)} ({stmt}) and Theorem 2.1")


def show_table(K1, K2):
    rows = [(2, J) for J in range(2, 8)] + Wt.known_pairs()
    width = max(len(str(Wt.mldeg_from(Wt.weights(*f)[0], *f, K2))) for f in rows) + 2
    print("format    " + "".join(f"{'K = ' + str(K):>{width}}" for K in range(K1, K2 + 1)))
    for I, J in rows:
        W = Wt.weights(I, J)[0]
        print(f"{I} x {J} x K" + "".join(f"{Wt.mldeg_from(W, I, J, K):>{width}d}" for K in range(K1, K2 + 1)))


def show_list():
    for kind, table in (("verify", VERIFY), ("check", CHECK)):
        print(f"python -m ntwi_mldeg {kind} TARGET")
        for name, (what, tm, _) in table.items():
            print(f"  {name:14s} {tm:>12s}   {what}")
        print()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {"from_scratch": "--from-scratch" in argv, "recount": "--recount" in argv, "procs": 24}
    if "--procs" in argv:
        i = argv.index("--procs")
        opts["procs"] = int(argv[i + 1])
        del argv[i:i + 2]
    argv = [a for a in argv if a not in ("--from-scratch", "--recount")]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    if all(a.isdigit() for a in argv) and len(argv) in (2, 3):
        sizes = [int(a) for a in argv]
        if min(sizes) < 2:
            sys.exit("the sizes must be at least 2")
        show_degree(*sizes) if len(sizes) == 3 else show_formula(*sizes)
    elif argv[0] == "table":
        K1, K2 = (int(argv[1]), int(argv[2])) if len(argv) == 3 else (2, 7)
        show_table(K1, K2)
    elif argv[0] == "list":
        show_list()
    elif argv[0] in ("verify", "check"):
        sys.exit(0 if run(argv[0], argv[1:], opts) else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
