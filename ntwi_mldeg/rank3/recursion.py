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

import hashlib

import networkx as nx
import pynauty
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


def canon(n, lines, marks=None):
    """16-byte digest of the pynauty canonical certificate of the coloured point/line incidence graph."""
    lines = sorted(sorted(L) for L in lines)
    adj = {p: [] for p in range(n)}
    for k, L in enumerate(lines):
        adj[n + k] = list(L)
    cols = defaultdict(set)
    for p in range(n):
        cols["p" + (marks[p] if marks else "")].add(p)
    cols["z"] = set(range(n, n + len(lines)))
    keys = sorted(k for k in cols if cols[k])
    g = pynauty.Graph(n + len(lines), adjacency_dict=adj, vertex_coloring=[cols[k] for k in keys])
    lab = tuple((k, len(cols[k])) for k in keys)
    return hashlib.blake2b(repr(lab).encode() + pynauty.certificate(g), digest_size=16).digest()


class IsoMemo:
    def __init__(self):
        self.d = {}

    def find(self, G):
        v = self.d.get(G)
        return G, (None if v is None else G), v

    def get(self, G):
        return self.d.get(G)

    def put(self, G, v):
        self.d[G] = v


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
    BASE[canon(*norm(n, lines))] = value
MISSING = []


class Strata:
    def __init__(self):
        self.memo = IsoMemo()
        self.calls = 0

    def chi(self, n, lines):
        n, lines = norm(n, lines)
        G = canon(n, lines)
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
            if G in BASE:
                self.memo.put(G, BASE[G])
                return BASE[G]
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
    Points 0,1,2 are e1,e2,e3; columns are added one at a time and may not lie on a line e_i e_j.
    The last stage is streamed: each extension is evaluated directly (st.chi memoizes up to isomorphism)."""
    coord = {frozenset(p) for p in itertools.combinations(range(3), 2)}
    states = [(4, frozenset(), 1)]
    out = {}
    for m in range(1, mmax + 1):
        marks = "eeec" + "c" * (m - 1)
        Vm = defaultdict(int)
        if m == 1:
            Vm[beta(4, frozenset())] += st.chi(4, frozenset())
        elif m < mmax:
            new = {}
            newstates = []
            for n, lines, mult in states:
                fl = [F for F in flats(n, lines) if F not in coord]
                for fam in disjoint_families(fl, 0, frozenset()):
                    n2, l2 = extend(n, lines, frozenset(fam))
                    G = canon(n2, l2, marks)
                    idx = new.get(G)
                    if idx is None:
                        new[G] = len(newstates)
                        newstates.append([n2, l2, mult])
                    else:
                        newstates[idx][2] += mult
            states = [tuple(x) for x in newstates]
            del new
            for n, lines, mult in states:
                Vm[beta(n, lines)] += mult * st.chi(n, lines)
        else:
            raw = 0
            t0 = __import__("time").time()
            for si, (n, lines, mult) in enumerate(states):
                if si % 500 == 0:
                    log(f"  m={m}: extending+evaluating {si}/{len(states)}; {raw} extensions, {st.calls} strata")
                fl = [F for F in flats(n, lines) if F not in coord]
                for fam in disjoint_families(fl, 0, frozenset()):
                    n2, l2 = extend(n, lines, frozenset(fam))
                    raw += 1
                    Vm[beta(n2, l2)] += mult * st.chi(n2, l2)
        out[m] = dict(sorted(Vm.items()))
        log(f"m={m}: {len(states)} classes, {st.calls} strata computed; V_{m} = {out[m]}")
    return out


def stirling2(n, k):
    return sum((-1) ** (k - j) * comb(k, j) * j ** n for j in range(k + 1)) // __import__("math").factorial(k)
