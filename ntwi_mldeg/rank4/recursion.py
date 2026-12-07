"""Rank-4 deletion recursion for chi(X(M)), M a simple rank-4 matroid (points in P^3), and V^(4)_m for 4 x J tables.

Matroid: (n, lines, planes), lines = rank-2 flats with >= 3 points, planes = rank-3 flats with >= 4 points, as bitmasks.
A single-element extension N + x is given by its modular cut, equivalently by the linear subclass of hyperplanes
(rank-3 flats) whose span contains x.  Lemma (rank 4): for N with a frame and S a set of <= 2 flats of N,
    sum over extensions E containing <S> of chi(X(N +_E x)) = c_S chi(X(N)),
with c_S the Euler characteristic of (intersection of the spans of S) minus the points of N on it:
    {} : 4 - n;   {H} : 3 - |H|;   {L} : 2 - |L|;   {H1, H2} : 2 - |H1 & H2|;
    {H, L}, L not in H : 1 if H & L empty else 0;   {L1, L2} : 1 if coplanar and disjoint else 0;
    {H1, H2, H3} not a pencil by the matroid (a point of some pairwise meet off the third) : 1 if the triple meet is
    empty else 0 (three planes not in a pencil meet in one point, a point of N only if it lies in all three flats).
Proper extensions of the cut have strictly fewer bases, so the recursion terminates.
"""
import itertools
import sys
from collections import defaultdict

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher

sys.setrecursionlimit(100000)


def bits(m):
    out, i = [], 0
    while m:
        if m & 1:
            out.append(i)
        m >>= 1
        i += 1
    return out


def pc(m):
    return bin(m).count("1")


class M4:
    __slots__ = ("n", "lines", "planes", "_hyp", "_col", "_rk")

    def __init__(self, n, lines, planes):
        self.n = n
        self.lines = frozenset(lines)
        self.planes = frozenset(planes)
        self._hyp = None
        self._col = None
        self._rk = {}

    def key(self):
        return (self.n, self.lines, self.planes)

    def rank(self, m):
        r = self._rk.get(m)
        if r is not None:
            return r
        k = pc(m)
        if k <= 2:
            r = k
        elif any(m & L == m for L in self.lines):
            r = 2
        elif k == 3 or any(m & H == m for H in self.planes):
            r = 3
        else:
            r = 4
        self._rk[m] = r
        return r

    def cl2(self, m):
        """closure of a rank-2 set"""
        for L in self.lines:
            if m & L == m:
                return L
        return m

    def cl3(self, m):
        for H in self.planes:
            if m & H == m:
                return H
        return m

    def hyperplanes(self):
        if self._hyp is None:
            hs = set(self.planes)
            for t in itertools.combinations(range(self.n), 3):
                m = (1 << t[0]) | (1 << t[1]) | (1 << t[2])
                if self.rank(m) == 3:
                    hs.add(self.cl3(m))
            self._hyp = sorted(hs)
        return self._hyp

    def colines(self):
        if self._col is None:
            cs = set(self.lines)
            for a, b in itertools.combinations(range(self.n), 2):
                cs.add(self.cl2((1 << a) | (1 << b)))
            self._col = sorted(cs)
        return self._col

    def nbases(self):
        return sum(1 for t in itertools.combinations(range(self.n), 4) if self.rank(sum(1 << i for i in t)) == 4)

    def beta(self):
        n = self.n
        tot = 0
        for m in range(1 << n):
            tot += (-1) ** pc(m) * self.rank(m)
        return tot  # (-1)^r with r = 4

    def has_frame(self, avoid=-1):
        pts = [p for p in range(self.n) if p != avoid]
        for F in itertools.combinations(pts, 5):
            if all(self.rank(sum(1 << i for i in q)) == 4 for q in itertools.combinations(F, 4)):
                return True
        return False

    def delete(self, a):
        def sq(m):  # remove bit a and shift
            low = m & ((1 << a) - 1)
            high = (m >> (a + 1)) << a
            return low | high
        lines = [sq(L & ~(1 << a)) for L in self.lines]
        planes = [sq(H & ~(1 << a)) for H in self.planes]
        return M4(self.n - 1, [L for L in lines if pc(L) >= 3], [H for H in planes if pc(H) >= 4])

    def cut_of(self, a):
        """The modular cut of a in M \\ a, as the set of hyperplanes of M \\ a whose closure in M contains a."""
        N = self.delete(a)

        def lift(m):  # mask of N -> mask of M (insert a zero bit at a)
            low = m & ((1 << a) - 1)
            high = (m >> a) << (a + 1)
            return low | high
        return N, frozenset(H for H in N.hyperplanes() if self.rank(lift(H) | (1 << a)) == 3)

    def extend(self, sub):
        """N + x for the linear subclass sub (set of hyperplanes); x = element n."""
        x = 1 << self.n
        hyps = self.hyperplanes()
        insub = set(sub)

        def incut(F):  # F a flat: in the cut iff every hyperplane containing F is in sub
            return all(H in insub for H in hyps if H & F == F)
        lines, planes = [], []
        for L in self.colines():
            c = incut(L)
            if c:
                lines.append(L | x)
            elif pc(L) >= 3:
                lines.append(L)
                if not any(H in insub for H in hyps if H & L == L):
                    planes.append(L | x)
        for H in hyps:
            if H in insub:
                planes.append(H | x)
            elif pc(H) >= 4:
                planes.append(H)
        return M4(self.n + 1, lines, planes)


# ---- linear subclasses ------------------------------------------------------------------------------------------
class Sub:
    """Linear subclasses of hyperplanes of N, closed under: H1, H2 in, r(H1 & H2) = 2  =>  all H containing it in."""

    def __init__(self, N):
        self.N = N
        self.hyps = N.hyperplanes()
        self.idx = {H: i for i, H in enumerate(self.hyps)}
        self.through = {}   # coline -> bitmask of hyperplane indices containing it
        for L in N.colines():
            self.through[L] = sum(1 << i for i, H in enumerate(self.hyps) if H & L == L)
        self.pair = {}      # (i, j) -> coline index mask of hyperplanes containing H_i & H_j if it has rank 2
        for i, j in itertools.combinations(range(len(self.hyps)), 2):
            I = self.hyps[i] & self.hyps[j]
            if N.rank(I) == 2:
                self.pair[(i, j)] = self.through[N.cl2(I)]
        self.pt = [sum(1 << i for i, H in enumerate(self.hyps) if H >> p & 1) for p in range(N.n)]

    def close(self, IN):
        changed = True
        while changed:
            changed = False
            ids = bits(IN)
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    t = self.pair.get((ids[a], ids[b]))
                    if t is not None and t & ~IN:
                        IN |= t
                        changed = True
                        break
                if changed:
                    break
        return IN

    def gen(self, flats):
        """the closed subclass generated by all hyperplanes containing the given flats"""
        IN = 0
        for F in flats:
            IN |= sum(1 << i for i, H in enumerate(self.hyps) if H & F == F)
        return self.close(IN)

    def valid(self, IN, forbid):
        if any(P & ~IN == 0 for P in self.pt):       # x would be parallel to a point
            return False
        return not (IN & forbid)

    def enum(self, base=0, forbid=0):
        """all closed subclasses containing base, avoiding the hyperplane-index mask forbid, x not parallel"""
        base = self.close(base)
        if not self.valid(base, forbid):
            return []
        k = len(self.hyps)
        out = []

        def rec(i, IN, OUT):
            if i == k:
                out.append(IN)
                return
            if IN >> i & 1:
                rec(i + 1, IN, OUT)
                return
            rec(i + 1, IN, OUT | (1 << i))
            IN2 = self.close(IN | (1 << i))
            if not (IN2 & OUT) and self.valid(IN2, forbid):
                rec(i + 1, IN2, OUT)
        rec(0, base, 0)
        return out

    def to_set(self, IN):
        return frozenset(self.hyps[i] for i in bits(IN))


# ---- isomorphism ---------------------------------------------------------------------------------------------------
def graph(M, marks=None):
    G = nx.Graph()
    for p in range(M.n):
        G.add_node(("p", p), c="p" + (marks[p] if marks else ""))
    for k, L in enumerate(sorted(M.lines)):
        G.add_node(("l", k), c="l")
        for p in bits(L):
            G.add_edge(("p", p), ("l", k))
    for k, H in enumerate(sorted(M.planes)):
        G.add_node(("h", k), c="h")
        for p in bits(H):
            G.add_edge(("p", p), ("h", k))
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
                return H, v
        return None, None

    def put(self, G, v):
        self.d[self._key(G)].append((G, v))


# ---- the recursion -------------------------------------------------------------------------------------------------
def c_S(N, S):
    S = list(S)
    if not S:
        return 4 - N.n
    if len(S) == 1:
        F = S[0]
        return (3 if N.rank(F) == 3 else 2) - pc(F)
    if len(S) == 3:   # three hyperplanes, not a pencil (checked by triple_ok): they meet in one point
        return 0 if S[0] & S[1] & S[2] else 1
    F1, F2 = S
    r1, r2 = N.rank(F1), N.rank(F2)
    if F1 & F2 == F1:
        return c_S(N, [F1])
    if F1 & F2 == F2:
        return c_S(N, [F2])
    if r1 == 3 and r2 == 3:
        return 2 - pc(F1 & F2)
    if r1 == 2 and r2 == 2:
        return 1 if (N.rank(F1 | F2) == 3 and not F1 & F2) else 0
    return 0 if F1 & F2 else 1


def triple_ok(N, S):
    """Three hyperplanes whose spans are, by the matroid alone, not in a pencil."""
    if any(N.rank(F) != 3 for F in S):
        return False
    for i in range(3):
        I = S[(i + 1) % 3] & S[(i + 2) % 3]
        if I & ~S[i]:
            return True          # a point of the pairwise meet lies off the third plane
    return False


BASE = {}


class Strata4:
    def __init__(self, solver=None, log=print):
        self.memo = IsoMemo()
        self.calls = 0
        self.missing = []
        self.solver = solver
        self.log = log

    def chi(self, M):
        G = graph(M)
        H, v = self.memo.find(G)
        if H is not None:
            return v
        self.calls += 1
        if M.n == 5:
            assert M.has_frame()
            self.memo.put(G, 1)
            return 1
        choice = None
        for a in range(M.n):
            if not M.has_frame(avoid=a):
                continue
            N, cut = M.cut_of(a)
            sub = Sub(N)
            target = sum(1 << sub.idx[H] for H in cut)
            flats = [F for F in N.colines() + N.hyperplanes() if sub.gen([F]) & ~target == 0]
            # generators: S with |S| <= 2 whose generated subclass is the cut
            hyp_in = [F for F in flats if N.rank(F) == 3]
            cands = [()] + [(F,) for F in flats] + list(itertools.combinations(flats, 2))
            cands += [T for T in itertools.combinations(hyp_in, 3) if triple_ok(N, T)]
            for S in cands:
                if sub.gen(S) == target:
                    choice = (a, N, sub, target, S)
                    break
            if choice:
                break
        if choice is None:
            pen = self.pencil(M)
            if pen is not None:
                a, N, sub, target, S, Pi = pen
                val = 0
                for IN in sub.enum(base=sub.gen(list(S) + [Pi])):
                    val += self.chi(N.extend(sub.to_set(IN)))
                for IN in sub.enum(base=target):
                    if IN != target:
                        val -= self.chi(N.extend(sub.to_set(IN)))
                self.memo.put(G, val)
                return val
        if choice is None:
            for name, (Hg, val) in BASE.items():
                if GraphMatcher(G, Hg, node_match=lambda x, y: x["c"] == y["c"]).is_isomorphic():
                    self.memo.put(G, val)
                    return val
            self.missing.append(M)
            if self.solver is None:
                raise KeyError("base case needed")
            val = self.solver(M)
            self.log(f"base case n={M.n}: lines {[bits(L) for L in M.lines]}, planes {[bits(H) for H in M.planes]}: chi = {val}")
            BASE[f"b{len(BASE)}"] = (G, val)
            self.memo.put(G, val)
            return val
        a, N, sub, target, S = choice
        val = c_S(N, S) * self.chi(N)
        for IN in sub.enum(base=target):
            if IN != target:
                val -= self.chi(N.extend(sub.to_set(IN)))
        self.memo.put(G, val)
        return val


def _pencil(self, M):
    """A point a outside a frame whose cut is generated by >= 3 hyperplanes with all pairwise meets equal to one
    point p (so in a realization they form a pencil through p), and a hyperplane Pi of N missing p, not in the cut.
    Then chi(X(M)) = sum_{E >= <S, Pi>} chi(X(N+E)) - sum_{E > cut} chi(X(N+E))."""
    for a in range(M.n):
        if not M.has_frame(avoid=a):
            continue
        N, cut = M.cut_of(a)
        sub = Sub(N)
        target = sum(1 << sub.idx[H] for H in cut)
        hyp_in = [H for H in cut]
        for k in range(3, len(hyp_in) + 1):
            for S in itertools.combinations(hyp_in, k):
                T = S[0]
                for H in S[1:]:
                    T &= H
                if pc(T) != 1 or any((S[i] & S[j]) != T for i, j in itertools.combinations(range(k), 2)):
                    continue
                if sub.gen(S) != target:
                    continue
                for Pi in N.hyperplanes():
                    if not Pi & T and Pi not in cut:
                        return a, N, sub, target, S, Pi
    return None


Strata4.pencil = _pencil


# ---- V^(4)_m ----------------------------------------------------------------------------------------------------
def frame():
    return M4(5, [], [])


def V4(st, mmax, log=print):
    """V_m(s), m <= mmax: chi of {A in T_{4,m}, distinct columns, beta = s}; points 0..3 = e_i, 4 = (1,1,1,1)."""
    states = [(frame(), "eeeec", 1)]
    out = {}
    for m in range(1, mmax + 1):
        if m > 1:
            new = IsoMemo()
            ns = []
            for N, marks, mult in states:
                sub = Sub(N)
                coord = 0
                for t in itertools.combinations(range(4), 3):
                    F = sum(1 << i for i in t)
                    coord |= 1 << sub.idx[N.cl3(F)]
                for IN in sub.enum(forbid=coord):
                    M = N.extend(sub.to_set(IN))
                    mk = marks + "c"
                    G = graph(M, mk)
                    H, idx = new.find(G)
                    if H is None:
                        new.put(G, len(ns))
                        ns.append([M, mk, mult])
                    else:
                        ns[idx][2] += mult
            states = [tuple(s) for s in ns]
        Vm = defaultdict(int)
        for M, marks, mult in states:
            Vm[M.beta()] += mult * st.chi(M)
        out[m] = dict(sorted(Vm.items()))
        log(f"m={m}: {len(states)} marked classes, {st.calls} strata; V4_{m} = {out[m]}")
    return out
