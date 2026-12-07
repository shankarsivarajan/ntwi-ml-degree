"""The arrangement A2(v) over the plane of v = (1, y, z), symbolically (Section 7.2).

Returns the 25 primitive line vectors spanning the lines of A2(v) for generic v (entries in Z[y, z]), the content
factors removed in making them primitive, and the irreducible factors of all 3x3 determinants of triples of them and
of the contents of their pairwise cross products.  Apart from y and z, which do not vanish on the torus, these factors
are the 53 curves of the proof of Proposition 7.4.
"""
from itertools import combinations

import flint

R = flint.fmpz_mpoly_ctx.get(("y", "z"), "lex")
Y, Z = R.gens()
ONE, ZERO = R.from_dict({(0, 0): 1}), R.from_dict({})


def _const(*a):
    return tuple(R.from_dict({(0, 0): x}) for x in a)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _det3(a, b, c):
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def _iszero(v):
    return all(x == 0 for x in v)


def _content(v):
    g = ZERO
    for x in v:
        g = x if g == 0 else g.gcd(x)
    return g


def _primpart(v):
    g = _content(v)
    w = tuple(x / g for x in v)   # exact division
    first = next(x for x in w if x != 0)
    if list(first.coeffs())[0] < 0:
        w = tuple(-t for t in w)
    return g, w


def compute():
    P = [_const(1, 0, 0), _const(0, 1, 0), _const(0, 0, 1), _const(1, 1, 1), (ONE, Y, Z)]   # e1, e2, e3, u, v
    L1 = {(i, j): _cross(P[i], P[j]) for i, j in combinations(range(5), 2)}
    Q = {}
    for a, b in combinations(sorted(L1), 2):
        q = _cross(L1[a], L1[b])
        if not _iszero(q):
            Q[(a, b)] = q
    classes = {}   # primitive vector -> contents seen
    def addline(vec):
        if _iszero(vec):
            return
        g, w = _primpart(vec)
        classes.setdefault(tuple(str(x) for x in w), {"w": w, "h": set()})["h"].add(str(g))
    for vec in L1.values():
        addline(vec)                       # lines of A(P_v)
    for a in range(5):
        for q in Q.values():
            addline(_cross(P[a], q))       # lines from a point of P_v to an intersection point
    W = list(classes.values())
    facs = {}
    def addfac(p):
        if p == 0:
            return
        for f, _ in p.factor()[1]:
            if f.total_degree() == 0:
                continue
            if list(f.coeffs())[0] < 0:
                f = -f
            facs[str(f)] = f
    for i, j, k in combinations(range(len(W)), 3):
        addfac(_det3(W[i]["w"], W[j]["w"], W[k]["w"]))
    for i, j in combinations(range(len(W)), 2):
        addfac(_content(_cross(W[i]["w"], W[j]["w"])))
    return {"W": [[str(x) for x in c["w"]] for c in W],
            "H": sorted(set().union(*[c["h"] for c in W])),
            "facs": sorted(facs)}
