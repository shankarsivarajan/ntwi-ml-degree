"""Exact Euler characteristics of rank-3 matroid realization spaces by the line-refined deletion recursion.

A simple rank-3 matroid on points 0..n-1 is given by its lines (flats with >= 3 points).  X(M) is the space of
configurations in P^2 with matroid exactly M and a fixed projective frame (4 points, no three collinear).

Recursion.  Pick a point a outside some frame of M lying on at most two lines of M, N = M minus a, and S the flats of
N through which a passes (|S| <= 2).  Over each configuration of N, the positions of a on all flats of S form
    P^2 minus the points of N            (S empty,   chi = 3 - |N|)
    a flat L minus its points            (S = {L},   chi = 2 - |L|)
    the point where two flats meet       (|S| = 2,   chi = 1)
independently of the configuration.  Partitioning those positions by the exact set S' of flats through a:
    chi(X(N+S)) = c * chi(X(N)) - sum_{S' > S} chi(X(N+S')),
where S' runs over sets of pairwise disjoint flats of N containing S.  Each N+S' has more collinearities (smaller
beta), so the recursion terminates; matroids with no deletable point are base cases, handled in BASE.
"""
import itertools
import sys
from collections import defaultdict
from math import comb

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher

sys.setrecursionlimit(100000)


def norm(n, lines):
    return n, frozenset(frozenset(L) for L in lines if len(L) >= 3)


def flats(n, lines):
    """All rank-2 flats: the lines and the pairs not contained in a line."""
    out = list(lines)
    for i, j in itertools.combinations(range(n), 2):
        if not any(i in L and j in L for L in lines):
            out.append(frozenset((i, j)))
    return out


def collinear(lines, T):
    return any(T <= L for L in lines)


def has_frame(n, lines, avoid=None):
    pts = [p for p in range(n) if p != avoid]
    for F in itertools.combinations(pts, 4):
        if not any(collinear(lines, frozenset(T)) for T in itertools.combinations(F, 3)):
            return True
    return False


def beta(n, lines):
    return comb(n - 2, 2) - sum(comb(len(L) - 1, 2) for L in lines)


def graph(n, lines, marks=None):
    G = nx.Graph()
    for p in range(n):
        G.add_node(("p", p), c="p" + (marks[p] if marks else ""))
    for k, L in enumerate(sorted(lines, key=sorted)):
        G.add_node(("l", k), c="l")
        for p in L:
            G.add_edge(("p", p), ("l", k))
    return G


class IsoMemo:
    def __init__(self):
        self.d = defaultdict(list)

    def _key(self, G):
        return nx.weisfeiler_lehman_graph_hash(G, node_attr="c", iterations=4)

    def find(self, G):
        k = self._key(G)
        for H, v in self.d[k]:
            if GraphMatcher(G, H, node_match=lambda a, b: a["c"] == b["c"]).is_isomorphic():
                return k, H, v
        return k, None, None

    def get(self, G):
        return self.find(G)[2]

    def put(self, G, v):
        self.d[self._key(G)].append((G, v))


def delete(n, lines, a):
    rel = {p: (p if p < a else p - 1) for p in range(n) if p != a}
    newlines = []
    S = []
    for L in lines:
        Lr = frozenset(rel[p] for p in L if p != a)
        if a in L:
            S.append(Lr)
        if len(Lr) >= 3:
            newlines.append(Lr)
    return (n - 1, frozenset(newlines)), S


def extend(n, lines, Sp):
    """N + S': new point n on the flats in S'."""
    new = [L for L in lines if L not in Sp]
    new += [frozenset(F | {n}) for F in Sp]
    return n + 1, frozenset(new)


def disjoint_families(fl, start, used):
    """All sets of pairwise disjoint flats from fl (indices >= start) disjoint from 'used' (including empty)."""
    yield ()
    for i in range(start, len(fl)):
        F = fl[i]
        if not (F & used):
            for rest in disjoint_families(fl, i + 1, used | F):
                yield (F,) + rest


BASE = {}      # name -> (graph, chi) for the base cases, filled by register_base
def register_base(name, n, lines, value):
    """Register the Euler characteristic of a base case (a matroid with no deletable point)."""
    BASE[name] = (graph(*norm(n, lines)), value)
MISSING = []


class Strata:
    def __init__(self):
        self.memo = IsoMemo()
        self.calls = 0

    def chi(self, n, lines):
        n, lines = norm(n, lines)
        G = graph(n, lines)
        v = self.memo.get(G)
        if v is not None:
            return v
        self.calls += 1
        if n == 4:
            v = 1 if has_frame(n, lines) else None
            assert v is not None
            self.memo.put(G, v)
            return v
        a = None
        for p in range(n):
            if sum(p in L for L in lines) <= 2 and has_frame(n, lines, avoid=p):
                a = p
                break
        if a is None:
            for H, val in BASE.values():
                if GraphMatcher(G, H, node_match=lambda x, y: x["c"] == y["c"]).is_isomorphic():
                    self.memo.put(G, val)
                    return val
            MISSING.append((n, lines))
            raise KeyError(f"base case needed: n={n}, lines={sorted(map(sorted, lines))}")
        (m, Nl), S = delete(n, lines, a)
        S = frozenset(S)
        c = {0: 3 - m, 1: 2 - (len(next(iter(S))) if S else 0), 2: 1}[len(S)]
        val = c * self.chi(m, Nl)
        fl = flats(m, Nl)
        assert all(F in fl for F in S), (S, fl)
        rest = [F for F in fl if F not in S]
        used = frozenset().union(*S) if S else frozenset()
        for fam in disjoint_families(rest, 0, used):
            if fam:
                val -= self.chi(*extend(m, Nl, S | frozenset(fam)))
        self.memo.put(G, val)
        return val


def V(st, mmax, log=print):
    """V_m(s) for m = 1..mmax: chi of {A in T_3,m with distinct columns, beta = s}, by a DP over marked classes.
    Points 0,1,2 are e1,e2,e3; columns are added one at a time and may not lie on a line e_i e_j."""
    marks4 = "eeec"
    coord = {frozenset(p) for p in itertools.combinations(range(3), 2)}
    states = {0: (4, frozenset(), marks4, 1)}
    memo = IsoMemo()
    out = {}
    for m in range(1, mmax + 1):
        if m > 1:
            new = IsoMemo()
            newstates = []
            for (n, lines, marks, mult) in states.values():
                fl = [F for F in flats(n, lines) if F not in coord]
                for fam in disjoint_families(fl, 0, frozenset()):
                    n2, l2 = extend(n, lines, frozenset(fam))
                    mk2 = marks + "c"
                    G = graph(n2, l2, mk2)
                    k, H, idx = new.find(G)
                    if idx is None:
                        new.put(G, len(newstates))
                        newstates.append([n2, l2, mk2, mult])
                    else:
                        newstates[idx][3] += mult
            states = {i: tuple(s) for i, s in enumerate(newstates)}
        Vm = defaultdict(int)
        for (n, lines, marks, mult) in states.values():
            Vm[beta(n, lines)] += mult * st.chi(n, lines)
        out[m] = dict(sorted(Vm.items()))
        log(f"m={m}: {len(states)} marked classes, {st.calls} strata computed; V_{m} = {out[m]}")
    return out


def stirling2(n, k):
    return sum((-1) ** (k - j) * comb(k, j) * j ** n for j in range(k + 1)) // __import__("math").factorial(k)
