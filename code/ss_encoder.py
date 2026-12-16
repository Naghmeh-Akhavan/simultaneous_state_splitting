"""
Encoders for constrained systems by simultaneous state splitting of symbolic matrices.

Author: Naghmeh Akhavan (Department of Mathematics, University of Michigan)
Code for the paper "Simultaneous state splitting and decoding-window certification
for constrained coding, with applications to DNA data storage".

A labeled graph is stored as a list of edges (source, target, label).  Its symbolic
matrix is A = sum_a a * A_a, where A_a is the integral sub-matrix of label a.

Main steps (Adler-Coppersmith-Hassner construction, written in matrix form):
  1. constraint graph G and its q-th power G^q (labels are q-blocks);
  2. an (A^q, 2^p)-approximate eigenvector x  (Franaszek's algorithm);
  3. x-consistent out-splittings.  Each round is a simultaneous splitting:
     A_a = S R_a and A'_a = R_a S for every label a, with ONE division matrix S;
  4. pruning to out-degree exactly 2^p, merging of states with identical rows
     (simultaneous amalgamation), and assignment of input tags;
  5. the label-pair matrix P = sum_a A_a (x) A_a, used to compute the right-closing
     delay and the (memory, anticipation) of a sliding-block decoder.

Run `python code/ss_encoder.py tables` (from the project root) to regenerate
tables/results.tex, tables/optimized.tex, tables/literature.tex and
tables/lowerbound.tex, and to write the transition tables of all encoders to
encoders/.  Run `python code/ss_encoder.py study tables` for tables/seeds.tex and
tables/ablation.tex (robustness over seeds and ablation of the search; slower).
Run `python code/ss_encoder.py figure` to regenerate tables/comparison.tex (the
comparison figure) and `python code/ss_encoder.py timing` to re-certify every exported
encoder and measure the decoding time.
Random seeds: 2026 for the search, 1 for the simulations, 0-9 for the seed study.
"""

__author__ = "Naghmeh Akhavan"

from collections import defaultdict
import math
import random
import sys

import numpy as np

sys.setrecursionlimit(10000)
INF = float("inf")


# --------------------------------------------------------------------------
# Labeled graphs
# --------------------------------------------------------------------------
class LabeledGraph:
    def __init__(self, n_states, edges):
        self.n = n_states
        self.edges = list(edges)  # (s, t, label)

    def adjacency(self):
        A = np.zeros((self.n, self.n), dtype=float)
        for s, t, _ in self.edges:
            A[s, t] += 1
        return A

    def submatrices(self):
        subs = defaultdict(lambda: np.zeros((self.n, self.n), dtype=int))
        for s, t, lab in self.edges:
            subs[lab][s, t] += 1
        return dict(subs)

    def out_edges(self):
        out = defaultdict(list)
        for k, (s, t, lab) in enumerate(self.edges):
            out[s].append(k)
        return out

    def power(self, q):
        """q-th higher power: edges are paths of length q, labels are q-blocks."""
        out = defaultdict(list)
        for s, t, lab in self.edges:
            out[s].append((t, lab))
        edges = []
        for s in range(self.n):
            stack = [(s, ())]
            for _ in range(q):
                stack = [(t, w + (lab,)) for (u, w) in stack for (t, lab) in out[u]]
            edges += [(s, t, w) for (t, w) in stack]
        return LabeledGraph(self.n, edges)


def capacity(G):
    return math.log2(max(abs(np.linalg.eigvals(G.adjacency()))))


# --------------------------------------------------------------------------
# Constraint graphs
# --------------------------------------------------------------------------
def rll_graph(d, k):
    """Binary (d,k)-RLL: at least d and at most k zeros between consecutive ones.
    State i = number of zeros since the last one."""
    edges = []
    for i in range(k + 1):
        if i < k:
            edges.append((i, i + 1, "0"))
        if i >= d:
            edges.append((i, 0, "1"))
    return LabeledGraph(k + 1, edges)


def dna_homopolymer_graph(ell):
    """Quaternary DNA sequences with no run (homopolymer) longer than ell.
    State (x, r) = last base x and current run length r, 1 <= r <= ell."""
    bases = "ACGT"
    idx = {(x, r): i for i, (x, r) in enumerate((x, r) for x in bases for r in range(1, ell + 1))}
    edges = []
    for (x, r), i in idx.items():
        for y in bases:
            if y != x:
                edges.append((i, idx[(y, 1)], y))
            elif r < ell:
                edges.append((i, idx[(x, r + 1)], y))
    return LabeledGraph(len(idx), edges)


def dna_homopolymer_gc_graph(ell, window, lo, hi):
    """No homopolymer longer than ell, and every block of `window` consecutive bases
    (aligned to the block structure is NOT assumed: we track the running window) has
    between lo and hi bases in {G, C}.  States remember the last `window-1` bases."""
    bases = "ACGT"
    from itertools import product

    def ok(w):
        run = 1
        for a, b in zip(w, w[1:]):
            run = run + 1 if a == b else 1
            if run > ell:
                return False
        return True

    states = [w for w in product(bases, repeat=window - 1) if ok(w)]
    idx = {w: i for i, w in enumerate(states)}
    edges = []
    for w in states:
        for y in bases:
            full = w + (y,)
            gc = sum(c in "GC" for c in full)
            if ok(full) and lo <= gc <= hi:
                edges.append((idx[w], idx[full[1:]], y))
    G = LabeledGraph(len(states), edges)
    return restrict_to_sink_scc(G)


def restrict_to_sink_scc(G):
    """Keep the largest strongly connected component (constraint graphs here are
    irreducible after removing transient states)."""
    adj = defaultdict(list)
    for s, t, _ in G.edges:
        adj[s].append(t)
    comps = tarjan(G.n, adj)
    best = max(comps, key=len)
    keep = {v: i for i, v in enumerate(sorted(best))}
    edges = [(keep[s], keep[t], l) for s, t, l in G.edges if s in keep and t in keep]
    return LabeledGraph(len(keep), edges)


# --------------------------------------------------------------------------
# Approximate eigenvector (Franaszek)
# --------------------------------------------------------------------------
def approximate_eigenvector(G, n, max_start=10**6):
    A = G.adjacency().astype(np.int64)
    L = 1
    while L <= max_start:
        x = np.full(G.n, L, dtype=np.int64)
        while True:
            y = np.minimum(x, (A @ x) // n)
            if np.array_equal(x, y):
                break
            x = y
        if x.any():
            return x
        L *= 2
    raise ValueError("no approximate eigenvector found; rate too high?")


# --------------------------------------------------------------------------
# x-consistent state splitting (one round = one simultaneous splitting)
# --------------------------------------------------------------------------
def _min_zero_residue_subset(weights, n):
    """Nonempty subset of minimal total weight with total = 0 (mod n).
    Returns (total, list of positions) or None."""
    BIG = np.iinfo(np.int64).max // 4
    best = np.full(n, BIG, dtype=np.int64)  # minimal nonempty total with residue r
    take = []                                # take[pos][r]: edge pos used for residue r
    prev = []
    for w in weights:
        shifted = np.roll(best, w % n) + w   # extend an existing subset by this edge
        shifted[best[(np.arange(n) - w) % n] >= BIG] = BIG
        alone = np.full(n, BIG, dtype=np.int64)
        alone[w % n] = w
        cand = np.minimum(shifted, alone)
        use = cand < best
        prev.append(best.copy())
        take.append((use, alone < shifted))
        best = np.where(use, cand, best)
    if best[0] >= BIG:
        return None
    # reconstruct
    pos, r, chosen = len(weights) - 1, 0, []
    while pos >= 0:
        use, is_alone = take[pos]
        if use[r]:
            chosen.append(pos)
            if is_alone[r]:
                break
            r = (r - weights[pos]) % n
        pos -= 1
    return int(best[0]), chosen


def split_round(G, x, n, rng=None):
    """Find a state I with x_I > 1 and an x-consistent out-splitting of I.
    Returns (new graph, new weights, division matrix S) or None.
    With rng, the state and the subset are chosen at random among valid ones."""
    out = G.out_edges()
    order = sorted(range(G.n), key=lambda i: -x[i])
    if rng is not None:
        order = [i for i in order if x[i] > 1]
        rng.shuffle(order)
    for I in order:
        if x[I] <= 1:
            break
        eids = [e for e in out[I] if x[G.edges[e][1]] > 0]
        if rng is not None:
            rng.shuffle(eids)
        weights = [int(x[G.edges[e][1]]) for e in eids]
        found = _min_zero_residue_subset(weights, n)
        if found is None:
            continue
        S1, pos = found
        if not (0 < S1 < n * x[I]):
            continue
        E1 = {eids[p] for p in pos}
        x1 = S1 // n
        x2 = int(x[I]) - x1
        I1, I2 = I, G.n  # I keeps its index for part 1, part 2 is a new state
        new_edges = []
        for k, (s, t, lab) in enumerate(G.edges):
            src = s if s != I else (I1 if k in E1 else I2)
            tgts = [t] if t != I else [I1, I2]
            for tt in tgts:
                new_edges.append((src, tt, lab))
        H = LabeledGraph(G.n + 1, new_edges)
        x_new = np.append(x.copy(), x2)
        x_new[I1] = x1
        S = np.zeros((G.n, G.n + 1), dtype=int)  # division matrix V x W
        for v in range(G.n):
            S[v, v] = 1
        S[I, G.n] = 1
        return H, x_new, S
    return None


def remove_zero_states(G, x):
    keep = [i for i in range(G.n) if x[i] > 0]
    m = {v: i for i, v in enumerate(keep)}
    edges = [(m[s], m[t], l) for s, t, l in G.edges if s in m and t in m]
    return LabeledGraph(len(keep), edges), x[keep]


def state_split(G, x, n, max_rounds=10000, check_simultaneous=True, rng=None):
    """Repeat x-consistent splittings until all weights are <= 1.
    Every round is checked to be a simultaneous splitting A_a = S R_a, A'_a = R_a S."""
    G, x = remove_zero_states(G, x)
    rounds = []
    while (x > 1).any():
        res = split_round(G, x, n, rng)
        if res is None:
            raise RuntimeError("no x-consistent splitting found")
        H, x_new, S = res
        if check_simultaneous:
            verify_simultaneous_split(G, H, S)
        rounds.append(S)
        G, x = H, x_new
        if len(rounds) > max_rounds:
            raise RuntimeError("too many rounds")
    return G, x, rounds


def verify_simultaneous_split(G, H, S):
    """Check A_a = S R_a and B_a = R_a S for every label a, with the same S."""
    subsA, subsB = G.submatrices(), H.submatrices()
    for lab, Ba in subsB.items():
        # R_a: rows indexed by states of H, columns by states of G.  State v of G keeps
        # index v in H (the new copy of the split state gets the last index), so the
        # first G.n columns of B_a give R_a.
        Ra = Ba[:, :G.n]
        # B_a = R_a S requires each column of B_a to be copied along a class of S
        assert np.array_equal(Ra @ S, Ba), "not of the form R S"
        Aa = subsA.get(lab, np.zeros((G.n, G.n), dtype=int))
        assert np.array_equal(S @ Ra, Aa), "S R_a != A_a"


# --------------------------------------------------------------------------
# Pruning, amalgamation (state merging) and tag assignment
# --------------------------------------------------------------------------
def prune(G, n, start=0):
    out = G.out_edges()
    edges = []
    for s in range(G.n):
        es = sorted(out[s], key=lambda e: (G.edges[e][2], G.edges[e][1]))
        assert len(es) >= n, "state with out-degree < n"
        edges += [G.edges[e] for e in es[:n]]
    H = LabeledGraph(G.n, edges)
    return restrict_reachable(H, start)


def restrict_reachable(G, start=0):
    adj = defaultdict(list)
    for s, t, _ in G.edges:
        adj[s].append(t)
    seen, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    m = {v: i for i, v in enumerate(sorted(seen))}
    return LabeledGraph(len(m), [(m[s], m[t], l) for s, t, l in G.edges if s in m])


def merge_identical_rows(G):
    """Simultaneous in-amalgamation: merge states whose symbolic rows coincide,
    i.e. A_a(I, .) = A_a(J, .) for every label a."""
    while True:
        out = G.out_edges()
        rows = {}
        rep = list(range(G.n))
        for s in range(G.n):
            key = tuple(sorted((G.edges[e][2], G.edges[e][1]) for e in out[s]))
            if key in rows:
                rep[s] = rows[key]
            else:
                rows[key] = s
        if all(rep[s] == s for s in range(G.n)):
            return G
        keep = sorted(set(rep))
        m = {v: i for i, v in enumerate(keep)}
        edges = [(m[s], m[rep[t]], l) for s, t, l in G.edges if rep[s] == s]
        G = LabeledGraph(len(keep), edges)


class Encoder:
    def __init__(self, G, n, rng=None):
        self.G, self.n = G, n
        out = G.out_edges()
        self.tag = {}
        self.by_tag = {}
        for s in range(G.n):
            es = sorted(out[s], key=lambda e: G.edges[e][2])
            if rng is not None:
                rng.shuffle(es)
            assert len(es) == n
            for k, e in enumerate(es):
                self.tag[e] = k
                self.by_tag[(s, k)] = e

    def encode(self, tags, start=0):
        s, labels = start, []
        for k in tags:
            e = self.by_tag[(s, k)]
            labels.append(self.G.edges[e][2])
            s = self.G.edges[e][1]
        return labels


# --------------------------------------------------------------------------
# Label-pair matrix P = sum_a A_a (x) A_a: right-closing delay and definiteness
# --------------------------------------------------------------------------
def tarjan(nv, adj):
    index, low, onst, st, comps = {}, {}, set(), [], []
    counter = [0]
    for root in range(nv):
        if root in index:
            continue
        work = [(root, iter(adj[root]))]
        index[root] = low[root] = counter[0]; counter[0] += 1
        st.append(root); onst.add(root)
        while work:
            v, it = work[-1]
            pushed = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]; counter[0] += 1
                    st.append(w); onst.add(w)
                    work.append((w, iter(adj[w])))
                    pushed = True
                    break
                elif w in onst:
                    low[v] = min(low[v], index[w])
            if pushed:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = st.pop(); onst.discard(w); comp.append(w)
                    if w == v:
                        break
                comps.append(comp)
    return comps


def _longest(nv, adj):
    """Longest path (number of edges) starting at each vertex; INF if a cycle is reachable."""
    comps = tarjan(nv, adj)  # reverse topological order of the condensation
    comp_of = {}
    for ci, c in enumerate(comps):
        for v in c:
            comp_of[v] = ci
    cyclic = [len(c) > 1 or any(v in adj[v] for v in c) for c in comps]
    best = [0] * nv
    for ci, c in enumerate(comps):  # successors' components come first
        for v in c:
            if cyclic[ci]:
                best[v] = INF
                continue
            b = 0
            for w in adj[v]:
                b = max(b, best[w] + 1)
            best[v] = b
    return best


def pair_graph(G, tag=None):
    """Vertices (i, j); one edge for every pair of edges (e, f) with the same label.
    Its adjacency matrix is sum_a A_a (x) A_a.  Returns adjacency lists and the list
    of off-diagonal edge pairs (e != f) as (source pair, target pair)."""
    N = G.n
    out_lab = defaultdict(lambda: defaultdict(list))
    for k, (s, t, lab) in enumerate(G.edges):
        out_lab[s][lab].append(k)
    adj = defaultdict(set)
    off = []
    for i in range(N):
        for j in range(N):
            li, lj = out_lab[i], out_lab[j]
            for lab in li.keys() & lj.keys():
                for e in li[lab]:
                    for f in lj[lab]:
                        u, v = i * N + j, G.edges[e][1] * N + G.edges[f][1]
                        adj[u].add(v)
                        differ = (e != f) if tag is None else (tag[e] != tag[f])
                        if differ:
                            off.append((u, v))
    return N * N, adj, off


def closing_and_window(G, tag=None):
    """Right-closing delay D (INF if not right-closing) and the smallest window
    (m, a) for which G is (m, a)-definite (None if not definite).  With a tag map,
    the window is the smallest one that determines the input TAG (not the edge):
    the same test with pairs of edges carrying different tags."""
    nv, adj, off = pair_graph(G)
    if tag is not None:
        _, _, off_tag = pair_graph(G, tag)
    adj = {u: list(vs) for u, vs in adj.items()}
    adj = defaultdict(list, adj)
    R = _longest(nv, adj)
    radj = defaultdict(list)
    for u, vs in adj.items():
        for v in vs:
            radj[v].append(u)
    L = _longest(nv, radj)
    N = G.n
    D = 0
    for u, v in off:
        if u // N == u % N:  # diverging at a common state
            D = max(D, R[v] + 1)
    if tag is not None:
        off = off_tag
    cands = sorted({0} | {R[v] + 1 for _, v in off if R[v] < INF})
    best = None
    for a in cands:
        need = [L[u] + 1 for u, v in off if R[v] >= a]
        m = max(need, default=0)
        if m < INF and (best is None or m + a < sum(best)):
            best = (int(m), int(a))
    return D, best


# --------------------------------------------------------------------------
# Sliding-block decoder and simulation
# --------------------------------------------------------------------------
class SlidingDecoder:
    def __init__(self, enc, m, a):
        self.enc, self.m, self.a = enc, m, a
        G = enc.G
        self.out_lab = defaultdict(lambda: defaultdict(list))
        self.in_lab = defaultdict(lambda: defaultdict(list))
        for k, (s, t, lab) in enumerate(G.edges):
            self.out_lab[s][lab].append(k)
            self.in_lab[t][lab].append(k)

    def decode_at(self, w, t):
        G = self.enc.G
        F = set(range(G.n))
        for k in range(max(0, t - self.m), t):
            F = {G.edges[e][1] for s in F for e in self.out_lab[s].get(w[k], ())}
        B = set(range(G.n))
        for k in range(min(len(w) - 1, t + self.a), t, -1):
            B = {G.edges[e][0] for s in B for e in self.in_lab[s].get(w[k], ())}
        cands = {self.enc.tag[e] for s in F for e in self.out_lab[s].get(w[t], ())
                 if G.edges[e][1] in B}
        return cands.pop() if len(cands) == 1 else None

    def decode(self, w):
        return [self.decode_at(w, t) for t in range(len(w))]


def check_constraint(symbols, constraint_graph):
    """Independent check: the symbol sequence is a path label in the constraint graph."""
    out = defaultdict(lambda: defaultdict(set))
    for s, t, lab in constraint_graph.edges:
        out[s][lab].add(t)
    cur = set(range(constraint_graph.n))
    for c in symbols:
        cur = {t for s in cur for t in out[s].get(c, ())}
        if not cur:
            return False
    return True


def certify_constraint(E, G0):
    """EXACT certificate that every path label of the encoder graph E (edge labels
    are q-blocks of symbols) is a word of the constrained system presented by the
    right-resolving graph G0.  Breadth-first search in the product of E with the
    subset automaton of G0, started at every state of E with the set of all states
    of G0; a reachable empty set is a violation.  Since the shift presented by G0
    is closed, this also certifies all bi-infinite output sequences.
    Returns (True, number of reachable product states) or (False, (state, edge))."""
    out = defaultdict(lambda: defaultdict(set))
    for s, t, lab in G0.edges:
        out[s][lab].add(t)

    def step(T, block):
        for c in block:
            T = frozenset(t for s in T for t in out[s].get(c, ()))
            if not T:
                break
        return T

    full = frozenset(range(G0.n))
    Eout = E.out_edges()
    seen = {(s, full) for s in range(E.n)}
    stack = list(seen)
    while stack:
        s, T = stack.pop()
        for e in Eout[s]:
            _, t, lab = E.edges[e]
            T2 = step(T, lab)
            if not T2:
                return False, (s, e)
            if (t, T2) not in seen:
                seen.add((t, T2))
                stack.append((t, T2))
    return True, len(seen)


def one_state_bound(G0, p, q):
    """Largest set C of q-blocks such that uv is a word of the constraint for all
    u, v in C (u = v allowed).  A one-state rate p:q encoder is a set of 2^p such
    blocks, so if the returned clique number is < 2^p no one-state encoder exists.
    (Conversely, when q is at least the memory of the constraint, a clique of size
    2^p is a one-state encoder.)  Words with identical compatibility rows and
    columns are grouped, and an exact maximum-weight clique is computed on the
    groups with networkx.  Returns (number of q-blocks, clique number, the blocks
    of one maximum clique)."""
    import networkx as nx
    N = G0.n
    delta = defaultdict(dict)
    for s, t, lab in G0.edges:
        assert lab not in delta[s], "constraint graph must be right-resolving"
        delta[s][lab] = t
    words = sorted({lab for _, _, lab in G0.power(q).edges})
    D = np.full((len(words), N + 1), N, dtype=np.int64)   # N = dead state
    for i, w in enumerate(words):
        for s in range(N):
            t = s
            for c in w:
                t = delta[t].get(c, N) if t < N else N
            D[i, s] = t
    W = len(words)
    comp = np.zeros((W, W), dtype=bool)
    for i in range(W):
        mid = D[i, :N]
        comp[i] = (D[:, mid] != N).any(axis=1)   # exists s: s -u-> mid -v-> alive
    groups = defaultdict(list)
    for i in range(W):
        groups[(comp[i].tobytes(), comp[:, i].tobytes())].append(i)
    reps = [(g[0], len(g)) for g in groups.values() if comp[g[0], g[0]]]
    H = nx.Graph()
    for k, (i, size) in enumerate(reps):
        H.add_node(k, weight=size)
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            i, j = reps[a][0], reps[b][0]
            if comp[i, j] and comp[j, i]:
                H.add_edge(a, b)
    members, omega = nx.max_weight_clique(H, weight="weight")
    blocks = [words[i] for k in members for i in groups[(comp[reps[k][0]].tobytes(),
                                                          comp[:, reps[k][0]].tobytes())]]
    return W, int(omega), blocks


def mr_lower_bound(G0, p, q):
    """Marcus-Roth lower bound [MR91], [MRS01, Theorem 7.2]: if G is a deterministic
    presentation of S, every (S, n)-encoder has at least min_x max_v x_v states, the
    minimum over (A_G, n)-approximate eigenvectors x.  Here S is the q-th power of
    the constraint and n = 2^p.  The minimum is the least L for which Franaszek's
    iteration started at L*1 (which gives the largest approximate eigenvector
    <= L*1) does not reach 0.  Both G0^q and its Moore minimization are deterministic
    presentations; the larger of the two bounds is returned."""
    n = 2 ** p
    best = 0
    for G in (G0.power(q), minimize_deterministic(G0.power(q))):
        A = G.adjacency().astype(np.int64)
        L = 1
        while True:
            x = np.full(G.n, L, dtype=np.int64)
            while True:
                y = np.minimum(x, (A @ x) // n)
                if np.array_equal(x, y):
                    break
                x = y
            if x.any():
                break
            L += 1
        best = max(best, L)
    return best


def block_encoder(G0, p, q):
    """A one-state rate p:q encoder (block code) if one exists, else None.
    Candidate from one_state_bound; it is accepted only after the exact
    certificate certify_constraint, so no memory assumption is needed."""
    n = 2 ** p
    _, omega, blocks = one_state_bound(G0, p, q)
    if omega < n:
        return None
    E = LabeledGraph(1, [(0, 0, w) for w in sorted(blocks)[:n]])
    ok, _ = certify_constraint(E, G0)
    return E if ok else None


def export_encoder(enc, path, title, info):
    """Write the transition table of an encoder: state, input tag, output block,
    next state.  Any state may be used as the initial state."""
    G, n = enc.G, enc.n
    bits = max(1, (n - 1).bit_length())
    with open(path, "w") as f:
        f.write(f"# {title}\n")
        f.write(f"# states={G.n}  tags per state={n}  right-closing delay D={info.get('delay')}"
                f"  tag-decoding window (m,a)={info.get('window')}\n")
        f.write("# state  tag  output  next_state\n")
        for s in range(G.n):
            for k in range(n):
                e = enc.by_tag[(s, k)]
                _, t, lab = G.edges[e]
                f.write(f"{s}\t{k:0{bits}b}\t{''.join(lab)}\t{t}\n")


def simulate(enc, dec, G0, q, n_blocks=3000, n_err=300, seed=1):
    rng = random.Random(seed)
    tags = [rng.randrange(enc.n) for _ in range(n_blocks)]
    w = enc.encode(tags)
    flat = [c for blk in w for c in blk]
    ok_constraint = check_constraint(flat, G0)
    m, a = dec.m, dec.a
    inner = range(m, n_blocks - a)
    import time
    t_start = time.perf_counter()
    dec_tags = [dec.decode_at(w, t) for t in inner]
    us_per_block = 1e6 * (time.perf_counter() - t_start) / len(inner)
    ok_decode = all(dec_tags[i] == tags[t] for i, t in enumerate(inner))
    # error propagation: one wrong symbol corrupts at most m + a + 1 decoded blocks
    worst = 0
    symbols = sorted({c for blk in w for c in blk})
    for _ in range(n_err):
        t0 = rng.randrange(m + a, n_blocks - m - a - 1)
        j = rng.randrange(q)
        blk = list(w[t0])
        blk[j] = rng.choice([c for c in symbols if c != blk[j]])
        w2 = list(w)
        w2[t0] = tuple(blk)
        bad = sum(dec.decode_at(w2, t) != tags[t] for t in range(t0 - a - 1, t0 + m + 2))
        worst = max(worst, bad)
    return ok_constraint, ok_decode, worst, us_per_block


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def build_encoder(G0, p, q, verbose=False):
    n = 2 ** p
    Gq = G0.power(q)
    x = approximate_eigenvector(Gq, n)
    H, xs, rounds = state_split(Gq, x, n)
    E = merge_identical_rows(prune(H, n))
    enc = Encoder(E, n)
    D, window = closing_and_window(E)
    info = dict(cap=capacity(G0), rate=p / q, x=x, rounds=len(rounds),
                split_states=H.n, enc_states=E.n, delay=D, window=window, S=rounds)
    if verbose:
        print(info)
    return enc, info


# --------------------------------------------------------------------------
# Encoder size optimization
# --------------------------------------------------------------------------
def minimize_deterministic(G):
    """Merge states of a deterministic graph with equal follower sets (Moore
    partition refinement).  This preserves the presented constrained system (and
    its capacity), but in general it is NOT a label-preserving conjugacy of edge
    shifts, so it is not a simultaneous amalgamation."""
    out = defaultdict(dict)
    for s, t, lab in G.edges:
        assert lab not in out[s], "graph is not deterministic"
        out[s][lab] = t
    block = [0] * G.n
    while True:
        sig = {}
        new = []
        for s in range(G.n):
            key = (block[s], tuple(sorted((lab, block[t]) for lab, t in out[s].items())))
            new.append(sig.setdefault(key, len(sig)))
        if len(sig) == len(set(block)):
            break
        block = new
    rep_of = {}
    for s in range(G.n):
        rep_of.setdefault(block[s], s)
    edges = [(block[s], block[t], lab) for s, t, lab in G.edges if rep_of[block[s]] == s]
    return LabeledGraph(len(rep_of), edges)


def small_approximate_eigenvector(G, n, exhaustive_limit=400000):
    """An (A, n)-approximate eigenvector with small sum (an upper bound for the
    number of encoder states).  Let x0 be Franaszek's vector and K = max(x0).  For
    small graphs the minimum of the sum is computed exactly over the box [0, K]^N
    (this is a minimum within the box, not necessarily a global one); otherwise
    greedy descent using Franaszek's iteration x <- min(x, floor(Ax/n)) is used,
    which gives no optimality guarantee."""
    A = G.adjacency().astype(np.int64)
    x0 = approximate_eigenvector(G, n)
    K = int(x0.max())

    def franaszek(start):
        x = start.copy()
        while True:
            y = np.minimum(x, (A @ x) // n)
            if np.array_equal(x, y):
                return x
            x = y

    best = x0
    if (K + 1) ** G.n <= exhaustive_limit:
        grids = np.array(np.meshgrid(*[np.arange(K + 1)] * G.n, indexing="ij")).reshape(G.n, -1)
        ok = np.all(A @ grids >= n * grids, axis=0) & (grids.sum(axis=0) > 0)
        cand = grids[:, ok]
        if cand.shape[1]:
            sums = cand.sum(axis=0)
            maxs = cand.max(axis=0)
            i = np.lexsort((maxs, sums))[0]
            best = cand[:, i]
        return best
    improved = True
    while improved:
        improved = False
        for i in np.argsort(-best):
            if best[i] == 0:
                continue
            start = best.copy()
            start[i] -= 1
            y = franaszek(start)
            if y.any() and y.sum() < best.sum():
                best, improved = y, True
                break
    return best


def follower_inclusion(G):
    """inc[u, v] = True iff the follower set of u is contained in that of v
    (deterministic G; greatest fixed point of the simulation relation)."""
    out = defaultdict(dict)
    for s_, t, lab in G.edges:
        out[s_][lab] = t
    N = G.n
    inc = np.ones((N, N), dtype=bool)
    changed = True
    while changed:
        changed = False
        for u in range(N):
            for v in range(N):
                if not inc[u, v] or u == v:
                    continue
                ov = out[v]
                for lab, t in out[u].items():
                    tv = ov.get(lab)
                    if tv is None or not inc[t, tv]:
                        inc[u, v] = False
                        changed = True
                        break
    return inc


def follower_merge(G, x, rng=None):
    """Preliminary state merging (Marcus-Roth-Siegel, Prop. 5.8): if F(u) is
    contained in F(u') and x_u = x_u' > 0, redirect all edges entering u' to u
    and delete u'.  The constraint can only shrink and x stays an approximate
    eigenvector.  Repeated until no such pair exists."""
    G, x = remove_zero_states(G, x)
    while True:
        inc = follower_inclusion(G)
        pairs = [(u, v) for u in range(G.n) for v in range(G.n)
                 if u != v and inc[u, v] and x[u] == x[v]]
        if not pairs:
            return G, x
        u, v = rng.choice(pairs) if rng is not None else pairs[0]
        edges = [(s_, u if t == v else t, lab) for s_, t, lab in G.edges if s_ != v]
        keep = [i for i in range(G.n) if i != v]
        m = {w: i for i, w in enumerate(keep)}
        G = LabeledGraph(len(keep), [(m[a], m[b], l) for a, b, l in edges])
        x = x[keep]


def merge_with_pruning(G, n, rng):
    """Greedy state merging that uses the freedom in pruning: two states whose
    rows share at least n edges (label, target) are both pruned to n common
    edges and merged.  Every state keeps out-degree >= n, and the language
    can only shrink, so the result is still an encoder for the constraint."""
    from collections import Counter
    edges = list(G.edges)
    alive = set(range(G.n))
    while True:
        rows = defaultdict(Counter)
        for s, t, lab in edges:
            rows[s][(lab, t)] += 1
        pairs = []
        live = sorted(alive)
        for i_idx, I in enumerate(live):
            for J in live[i_idx + 1:]:
                common = rows[I] & rows[J]
                if sum(common.values()) >= n:
                    pairs.append((I, J, common))
        if not pairs:
            break
        I, J, common = rng.choice(pairs)
        keep = list(common.elements())
        rng.shuffle(keep)
        keep = sorted(keep[:n])
        edges = [(s, t, lab) for s, t, lab in edges if s not in (I, J)]
        edges += [(I, t, lab) for lab, t in keep]
        edges = [(s, I if t == J else t, lab) for s, t, lab in edges]
        alive.discard(J)
    m = {v: i for i, v in enumerate(sorted(alive))}
    return LabeledGraph(len(m), [(m[s], m[t], l) for s, t, l in edges])


def prune_random(G, n, rng, start=0):
    out = G.out_edges()
    edges = []
    for s in range(G.n):
        es = list(out[s])
        assert len(es) >= n, "state with out-degree < n"
        rng.shuffle(es)
        edges += [G.edges[e] for e in es[:n]]
    return restrict_reachable(LabeledGraph(G.n, edges), start)


def best_tags(E, n, rng, tries):
    """Search over input-tag assignments (one random permutation of the tags at
    every state) for the shortest tag-decoding window of a fixed encoder graph."""
    enc = Encoder(E, n)
    _, win = closing_and_window(E, enc.tag)
    best = (enc, win)
    for _ in range(tries):
        cand = Encoder(E, n, rng)
        _, w = closing_and_window(E, cand.tag)
        if w is not None and (best[1] is None or sum(w) < sum(best[1])):
            best = (cand, w)
    return best


def optimize_encoder(G0, p, q, trials=100, seed=0, tag_tries=200, baseline=None,
                     prelim=True, split_mode="mixed", merge_prune=True, tag_search=True):
    """Randomized search over preliminary merges, splittings, prunings and merges,
    followed by a search over tag assignments.  The baseline encoder graph (if
    given) is included among the candidates.  Returns the encoder with the fewest
    states (ties: shorter window, smaller delay) and the one with the shortest
    tag-decoding window (ties: fewer states, smaller delay).
    split_mode: "mixed" (default) alternates deterministic splittings, as in the
    baseline ACH construction (even trials), with random splittings (odd trials);
    "random" or "deterministic" use only one kind.
    The flags switch off single steps of the search (used for the ablation study)."""
    n = 2 ** p
    rng = random.Random(seed)
    Gq0 = minimize_deterministic(G0.power(q))
    x0 = small_approximate_eigenvector(Gq0, n)
    graphs = [] if baseline is None else [baseline]
    for trial in range(trials):
        # preliminary merging (deterministic on the first trial, random afterwards)
        if prelim:
            Gq, x = follower_merge(Gq0, x0, rng if trial else None)
        else:
            Gq, x = remove_zero_states(Gq0, x0)
        try:
            randomize = split_mode == "random" or (split_mode == "mixed" and trial % 2 == 1)
            H, _, rounds = state_split(Gq, x, n, rng=rng if randomize else None,
                                       check_simultaneous=(trial == 0))
        except RuntimeError:
            continue
        E = merge_with_pruning(H, n, rng) if merge_prune else H
        graphs.append(merge_identical_rows(prune_random(E, n, rng, start=rng.randrange(E.n))))
    found = []
    for E in graphs:
        D, _ = closing_and_window(E)
        if D == INF:
            continue
        enc = Encoder(E, n)
        _, win = closing_and_window(E, enc.tag)
        if win is not None:
            found.append([enc, dict(states=E.n, delay=D, window=win)])
    if not found:
        return None
    # tag search on the most promising graphs
    found.sort(key=lambda f: (f[1]["states"], sum(f[1]["window"])))
    short = sorted(found, key=lambda f: (sum(f[1]["window"]), f[1]["states"]))
    seen = set()
    for f in (found[:5] + short[:5]) if tag_search else []:
        if id(f) in seen:
            continue
        seen.add(id(f))
        enc, win = best_tags(f[0].G, n, rng, tag_tries)
        if sum(win) < sum(f[1]["window"]):
            f[0], f[1]["window"] = enc, win
    by_states = min(found, key=lambda f: (f[1]["states"], sum(f[1]["window"]), f[1]["delay"]))
    by_window = min(found, key=lambda f: (sum(f[1]["window"]), f[1]["states"], f[1]["delay"]))
    return dict(min_states=tuple(by_states), min_window=tuple(by_window), trials=trials,
                feasible=len(found), presentation=Gq0.n, x=x0, pareto=pareto_front(found))


def pareto_front(found):
    """Pareto frontier of (number of states, window length m + alpha + 1) over the
    candidate encoders: the pairs that no other candidate improves in both."""
    pts = sorted({(f[1]["states"], sum(f[1]["window"]) + 1) for f in found})
    front = []
    for s, w in pts:
        if not front or w < front[-1][1]:
            front.append((s, w))
    return front


EXPERIMENTS = [
    # name, constraint graph, p, q
    ("RLL $(1,3)$", lambda: rll_graph(1, 3), 1, 2),
    ("RLL $(2,7)$", lambda: rll_graph(2, 7), 1, 2),
    ("RLL $(1,7)$", lambda: rll_graph(1, 7), 2, 3),
    ("DNA, $r\\le 1$", lambda: dna_homopolymer_graph(1), 3, 2),
    ("DNA, $r\\le 2$", lambda: dna_homopolymer_graph(2), 9, 5),
    ("DNA, $r\\le 3$", lambda: dna_homopolymer_graph(3), 9, 5),
    ("DNA, $r\\le 2$, GC", lambda: dna_homopolymer_gc_graph(2, 4, 1, 3), 5, 3),
    ("DNA, $r\\le 2$, GC", lambda: dna_homopolymer_gc_graph(2, 4, 1, 3), 7, 4),
    ("DNA, $r\\le 3$, GC", lambda: dna_homopolymer_gc_graph(3, 4, 1, 3), 7, 4),
]


GOLDEN = ("golden mean", lambda: LabeledGraph(2, [(0, 0, "0"), (0, 1, "1"), (1, 0, "0")]), 2, 3)

# Published encoders, as reported in Marcus-Roth-Siegel (2001), Sections 4.3, 5.5, 7.2, 7.4.
LITERATURE = {
    "RLL $(1,7)$": [
        ("Adler--Hassner--Moussouris \\cite{adler1983patent}", "5", "--", "--"),
        ("Weathers--Wolf \\cite{weathers1991new}", "4", "2", "$(0,2)$"),
        ("lower bound \\cite{marcus1991bounds,ruckenstein2001lower}", "4", "2", "--"),
    ],
    "RLL $(2,7)$": [
        ("Franaszek \\cite{marcus2001introduction}", "6", "3", "$(0,3)$"),
        ("Howell \\cite{marcus2001introduction}", "5", "4", "--"),
        ("lower bound \\cite{marcus1991bounds,ruckenstein2001lower}", "5", "3", "--"),
    ],
}


def trials_for(name, G0):
    """(splitting trials, tag-assignment tries) per constraint."""
    return (2000, 300) if G0.n <= 12 else (100, 20)


def _verify(enc, info, G0, q):
    """Exact constraint certificate + simulation of the sliding-block decoder."""
    m, a = info["window"]
    dec = SlidingDecoder(enc, m, a)
    ok_c, ok_d, worst, us = simulate(enc, dec, G0, q)
    cert, _ = certify_constraint(enc.G, G0)
    print(f"    decoder: {enc.G.n} states, {len(enc.G.edges)} edges, window {m + a + 1} blocks, "
          f"{us:.1f} us/block (graph traversal, no lookup table)", flush=True)
    return cert and ok_c and ok_d, worst


def optimize_with_block_test(G0, p, q, **kw):
    """Step 0 of the search: if a one-state encoder (block code) exists it is optimal
    for both criteria (one state, window (0,0)); otherwise run optimize_encoder."""
    res = optimize_encoder(G0, p, q, **kw)
    blk = block_encoder(G0, p, q)
    if blk is not None:
        enc = Encoder(blk, 2 ** p)
        D, w = closing_and_window(blk, enc.tag)
        best = (enc, dict(states=1, delay=D, window=w))
        res = dict(res or {}, min_states=best, min_window=best, block=True, pareto=[(1, sum(w) + 1)])
    return res


def _slug(name, p, q):
    import re
    t = name.replace("\\le", "le").replace("$", "")
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").lower() + f"_rate{p}-{q}"


def main(outdir=None):
    """Reproduce all tables of the paper.  Writes results.tex (baseline ACH
    construction), optimized.tex (size/window optimization) and literature.tex
    (comparison with published RLL encoders) into outdir."""
    rows, orows, lit, lbrows = [], [], [], []
    for name, mk, p, q in EXPERIMENTS + [GOLDEN]:
        G0 = mk()
        enc, info = build_encoder(G0, p, q)
        m, a = info["window"] if info["window"] else (None, None)
        sim = ("--", "--", "--")
        if info["window"]:
            dec = SlidingDecoder(enc, m, a)
            sim = simulate(enc, dec, G0, q)
            cert, _ = certify_constraint(enc.G, G0)
            sim = (sim[0] and cert, sim[1], sim[2])
        row = (name, G0.n, f"{info['cap']:.4f}", f"{p}/{q}", f"{100*info['rate']/info['cap']:.1f}",
               int(info["x"].max()), info["rounds"], info["enc_states"],
               info["delay"], f"({m},{a})", sim[0] and sim[1], sim[2])
        if name != GOLDEN[0]:
            rows.append(row)
        print("baseline  | " + " | ".join(map(str, row)), flush=True)

        T, K = trials_for(name, G0)
        res = optimize_with_block_test(G0, p, q, trials=T, seed=2026, tag_tries=K, baseline=enc.G)
        e1, i1 = res["min_states"]
        e2, i2 = res["min_window"]
        v1, w1 = _verify(e1, i1, G0, q)
        v2, w2 = _verify(e2, i2, G0, q)
        orow = (name, f"{p}/{q}", res["presentation"], int(res["x"].sum()), info["enc_states"],
                i1["states"], i1["delay"], i1["window"], i2["states"], i2["delay"], i2["window"],
                v1 and v2, max(w1, w2), res["feasible"], res["trials"])
        orows.append(orow)
        print("optimized | " + " | ".join(map(str, orow)), flush=True)
        W, omega, _ = one_state_bound(G0, p, q)
        mr = mr_lower_bound(G0, p, q)
        lbrows.append((name, p, q, W, omega, mr, max(1 if omega >= 2 ** p else 2, mr), i1["states"]))
        print(f"    one-state test: omega={omega}, 2^p={2 ** p}; Marcus-Roth bound {mr}; "
              f"Pareto frontier (states, window length): {res.get('pareto')}", flush=True)
        if outdir:
            import os
            edir = os.path.join(os.path.dirname(os.path.abspath(outdir)), "encoders")
            os.makedirs(edir, exist_ok=True)
            title = f"{name.replace('$', '').replace(chr(92) + 'le', '<=')}, rate {p}:{q}"
            export_encoder(enc, os.path.join(edir, _slug(name, p, q) + "_baseline.txt"),
                           title + ", baseline ACH encoder", dict(delay=info["delay"], window=info["window"]))
            export_encoder(e1, os.path.join(edir, _slug(name, p, q) + "_fewest_states.txt"),
                           title + ", fewest states", i1)
            export_encoder(e2, os.path.join(edir, _slug(name, p, q) + "_shortest_window.txt"),
                           title + ", shortest tag-decoding window", i2)
        if name in LITERATURE:
            lit.append((name, p, q, info, i1, i2))
    if outdir:
        import os
        os.makedirs(outdir, exist_ok=True)
        hdr = "% generated by code/ss_encoder.py -- do not edit by hand\n"
        with open(os.path.join(outdir, "results.tex"), "w") as f:
            f.write(hdr)
            for r in rows:
                f.write(" & ".join([r[0], str(r[1]), r[2], f"${r[3]}$", r[4], str(r[5]), str(r[6]),
                                    str(r[7]), str(r[8]), f"${r[9]}$", "yes" if r[10] else "no",
                                    str(r[11])]) + " \\\\\n")
        with open(os.path.join(outdir, "optimized.tex"), "w") as f:
            f.write(hdr)
            for r in orows:
                f.write(" & ".join([r[0], f"${r[1]}$", str(r[2]), str(r[3]), str(r[4]),
                                    str(r[5]), str(r[6]), f"$({r[7][0]},{r[7][1]})$",
                                    str(r[8]), str(r[9]), f"$({r[10][0]},{r[10][1]})$",
                                    "yes" if r[11] else "no", str(r[12])]) + " \\\\\n")
        with open(os.path.join(outdir, "literature.tex"), "w") as f:
            f.write(hdr)
            for name, p, q, info, i1, i2 in lit:
                first = True
                entries = [(src, st, an, win) for src, st, an, win in LITERATURE[name]]
                entries += [("this paper, baseline (Table~\\ref{tab:results})", str(info["enc_states"]),
                             str(info["delay"]), f"$({info['window'][0]},{info['window'][1]})$"),
                            ("this paper, fewest states", str(i1["states"]), str(i1["delay"]),
                             f"$({i1['window'][0]},{i1['window'][1]})$"),
                            ("this paper, shortest window", str(i2["states"]), str(i2["delay"]),
                             f"$({i2['window'][0]},{i2['window'][1]})$")]
                for src, st, an, win in entries:
                    lead = f"\\multirow{{{len(entries)}}}{{*}}{{{name}, ${p}\\!:\\!{q}$}}" if first else ""
                    f.write(" & ".join([lead, src, st, an, win]) + " \\\\\n")
                    first = False
                f.write("\\hline\n")
        comparison_figure(os.path.join(os.path.dirname(os.path.abspath(outdir)), "encoders"),
                          os.path.join(outdir, "comparison.tex"))
        with open(os.path.join(outdir, "lowerbound.tex"), "w") as f:
            f.write(hdr)
            for name, p, q, W, omega, mr, lb, found in lbrows:
                f.write(" & ".join([name, f"${p}/{q}$", str(W), str(omega), str(2 ** p),
                                    "yes" if omega >= 2 ** p else "no", str(mr), str(lb),
                                    str(found)]) + " \\\\\n")
    return rows, orows


# --------------------------------------------------------------------------
# Robustness over seeds and ablation of the search steps
# --------------------------------------------------------------------------
ABLATION = [
    ("full search", {}),
    ("no preliminary merging", dict(prelim=False)),
    ("random splitting only", dict(split_mode="random")),
    ("deterministic splitting only", dict(split_mode="deterministic")),
    ("no merging by pruning", dict(merge_prune=False)),
    ("no tag search", dict(tag_search=False)),
]


def _study_task(args):
    """One run of the search: constraint k, ablation variant ci, seed sd."""
    import time
    k, ci, sd = args
    name, mk, p, q = (EXPERIMENTS + [GOLDEN])[k]
    G0 = mk()
    T, K = trials_for(name, G0)
    t0 = time.perf_counter()
    res = optimize_encoder(G0, p, q, trials=T, seed=sd, tag_tries=K, **ABLATION[ci][1])
    dt = time.perf_counter() - t0
    if res is None:
        return k, ci, sd, None, None, [], dt
    return (k, ci, sd, res["min_states"][1]["states"], sum(res["min_window"][1]["window"]) + 1,
            res["pareto"], dt)


def study(outdir, seeds=range(10), workers=None):
    """Writes seeds.tex and ablation.tex.  The randomized search alone (without the
    baseline encoder and without the block-code test) is run for every constraint,
    every variant of ABLATION and every seed; the runs are independent and are
    distributed over `workers` processes.
    seeds.tex: full search; fewest states and shortest tag-decoding window length
    m + alpha + 1 over the seeds, and the mean running time of one run.
    ablation.tex: for every variant, the Pareto frontier (states / window length) of
    all candidate encoders found with all seeds; the log lists the per-seed frontiers."""
    import os
    import platform
    import statistics
    from multiprocessing import Pool
    seeds = list(seeds)
    cases = EXPERIMENTS + [GOLDEN]
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 2))
    order = sorted(range(len(cases)), key=lambda k: -cases[k][3] * (cases[k][2] > 8))  # slow cases first
    tasks = [(k, ci, sd) for k in order for ci in range(len(ABLATION)) for sd in seeds]
    runs = {}
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_study_task, tasks):
            runs[r[:3]] = r[3:]
            print("run | " + " | ".join(map(str, r)), flush=True)
    srows, arows = [], []
    for k, (name, mk, p, q) in enumerate(cases):
        T, _ = trials_for(name, mk())
        full = [runs[(k, 0, sd)] for sd in seeds]
        st = [r[0] for r in full]
        wl = [r[1] for r in full]
        srows.append((name, p, q, T, min(st), statistics.median(st), max(st), st.count(min(st)),
                      min(wl), max(wl), wl.count(min(wl)), statistics.mean(r[3] for r in full)))
        print("seeds | " + " | ".join(map(str, srows[-1])), flush=True)
        row = [name, p, q]
        for ci, (label, _) in enumerate(ABLATION):
            per_seed = [tuple(runs[(k, ci, sd)][2]) for sd in seeds]
            union = pareto_front([[None, dict(states=s, window=(w - 1, 0))]
                                  for fr in per_seed for s, w in fr])
            same = sum(tuple(fr) == tuple(union) for fr in per_seed)
            row.append(union)
            print(f"ablation | {name} {p}/{q} | {label} | union {union} | seeds with this "
                  f"frontier {same}/{len(seeds)} | per seed {per_seed}", flush=True)
        arows.append(row)
    os.makedirs(outdir, exist_ok=True)
    hdr = ("% generated by code/ss_encoder.py study -- do not edit by hand\n"
           f"% {platform.platform()}, {platform.processor()}, Python {platform.python_version()}, "
           f"{workers} worker processes\n")
    ns = len(seeds)
    with open(os.path.join(outdir, "seeds.tex"), "w") as f:
        f.write(hdr)
        for (name, p, q, T, smin, smed, smax, scount, wmin, wmax, wcount, tmean) in srows:
            f.write(" & ".join([name, f"${p}/{q}$", str(T), f"{smin}/{smed:g}/{smax}",
                                f"{scount}/{ns}", f"{wmin}--{wmax}", f"{wcount}/{ns}",
                                f"{tmean:.1f}"]) + " \\\\\n")
    with open(os.path.join(outdir, "ablation.tex"), "w") as f:
        f.write(hdr)
        for row in arows:
            cells = [row[0], f"${row[1]}/{row[2]}$"]
            cells += ["--" if not c else ", ".join(f"{s}/{w}" for s, w in c) for c in row[3:]]
            f.write(" & ".join(cells) + " \\\\\n")


# --------------------------------------------------------------------------
# Decoding time of the exported encoders
# --------------------------------------------------------------------------
def load_encoder(path, n):
    """Read a transition table written by export_encoder."""
    rows = [l.split("\t") for l in open(path).read().splitlines() if l and not l.startswith("#")]
    edges = [(int(s), int(t), tuple(o)) for s, _, o, t in rows]
    E = LabeledGraph(1 + max(max(s, t) for s, t, _ in edges), edges)
    enc = Encoder.__new__(Encoder)
    enc.G, enc.n = E, n
    enc.tag = {k: int(r[1], 2) for k, r in enumerate(rows)}
    enc.by_tag = {(edges[k][0], enc.tag[k]): k for k in range(len(edges))}
    return enc


def check_encoder_shape(enc, q):
    """Elementary part of the encoder certificate: every output block has length q,
    every state has exactly n out-edges, and their input tags are exactly 0, ..., n-1."""
    out = enc.G.out_edges()
    return (all(len(lab) == q for _, _, lab in enc.G.edges)
            and all(sorted(enc.tag[e] for e in out[s]) == list(range(enc.n)) for s in range(enc.G.n)))


def comparison_figure(encdir="encoders", out="tables/comparison.tex"):
    """Figure: baseline vs optimized encoders, computed from the exported encoder files.
    Left panel: number of states (baseline vs fewest-state encoder); right panel: length
    m + alpha + 1 of the shortest tag-decoding window (baseline vs shortest-window
    encoder).  Every encoder is certified again before it is plotted.  Writes a
    self-contained TikZ picture (no pgfplots needed)."""
    import os
    rows = []
    for name, mk, p, q in EXPERIMENTS + [GOLDEN]:
        G0, vals = mk(), {}
        for kind in ("baseline", "fewest_states", "shortest_window"):
            enc = load_encoder(os.path.join(encdir, f"{_slug(name, p, q)}_{kind}.txt"), 2 ** p)
            cert, _ = certify_constraint(enc.G, G0)
            D, (m, a) = closing_and_window(enc.G, enc.tag)
            assert cert and check_encoder_shape(enc, q) and D < INF, (name, kind)
            vals[kind] = (enc.G.n, m + a + 1)
        rows.append((f"{name}, ${p}\\!:\\!{q}$", vals["baseline"][0], vals["fewest_states"][0],
                     vals["baseline"][1], vals["shortest_window"][1]))
    h, bw = 0.6, 0.22                       # row height, bar thickness (cm)
    panels = [(0.0, 0.33, 16, 5, "number of states", 1, 2),      # x0, cm per unit, ...
              (6.3, 0.5, 8, 2, "decoding window length (blocks)", 3, 4)]
    top = len(rows) * h
    L = ["% generated by code/ss_encoder.py figure -- do not edit by hand",
         "\\begin{tikzpicture}[font=\\footnotesize]",
         "\\definecolor{cmpbase}{HTML}{257DE0}\\definecolor{cmpopt}{HTML}{F47230}"]
    for i, r in enumerate(rows):
        y = top - (i + 0.5) * h
        L.append(f"\\node[anchor=east] at (-0.15,{y:.3f}) {{{r[0]}}};")
    for x0, sx, xmax, step, title, ib, io in panels:
        for t in range(0, xmax + 1, step):
            L.append(f"\\draw[black!12] ({x0 + t * sx:.3f},0) -- ({x0 + t * sx:.3f},{top:.3f});")
            L.append(f"\\node[anchor=north, black!60] at ({x0 + t * sx:.3f},0) {{{t}}};")
        L.append(f"\\draw[black!45] ({x0:.3f},0) -- ({x0:.3f},{top:.3f});")
        L.append(f"\\node[anchor=north] at ({x0 + xmax * sx / 2:.3f},-0.38) {{{title}}};")
        for i, r in enumerate(rows):
            y = top - (i + 0.5) * h
            for v, col, dy in ((r[ib], "cmpbase", 0.02), (r[io], "cmpopt", -0.02 - bw)):
                L.append(f"\\fill[{col}] ({x0:.3f},{y + dy:.3f}) rectangle ({x0 + v * sx:.3f},{y + dy + bw:.3f});")
                L.append(f"\\node[anchor=west, inner sep=1.5pt, font=\\scriptsize, black!75] "
                         f"at ({x0 + v * sx:.3f},{y + dy + bw / 2:.3f}) {{{v}}};")
    ly = top + 0.35
    L.append(f"\\fill[cmpbase] (0,{ly - 0.1:.3f}) rectangle (0.4,{ly + 0.1:.3f});"
             f"\\node[anchor=west] at (0.45,{ly:.3f}) {{baseline construction (Table~\\ref{{tab:results}})}};")
    L.append(f"\\fill[cmpopt] (6.3,{ly - 0.1:.3f}) rectangle (6.7,{ly + 0.1:.3f});"
             f"\\node[anchor=west] at (6.75,{ly:.3f}) {{optimized search (Table~\\ref{{tab:optimized}})}};")
    L.append("\\end{tikzpicture}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    return rows


def timing(encdir="encoders", reps=5):
    """For every exported encoder: re-certify it (block length, out-degree and tags,
    constraint, right-closing delay, tag-decoding window; the edge window is also shown),
    then encode 3000 random tags and decode them with the sliding-block decoder.  The
    time is the mean wall-clock time per decoded block, without building the decoder's
    edge index and without encoding; the median over `reps` repetitions is printed."""
    import glob
    import os
    import platform
    import re
    import statistics
    cases = {_slug(nm, p, q): (mk, p, q) for nm, mk, p, q in EXPERIMENTS + [GOLDEN]}
    print(f"{platform.platform()}, {platform.processor()}, Python {platform.python_version()}")
    paths = sorted(glob.glob(os.path.join(encdir, "*.txt")))
    if not paths:
        sys.exit(f"no encoder files in {encdir!r}; run this command from the repository root")
    for path in paths:
        base = os.path.basename(path)
        mk, p, q = cases[re.sub(r"_(baseline|fewest_states|shortest_window)\.txt$", "", base)]
        G0 = mk()
        enc = load_encoder(path, 2 ** p)
        cert, _ = certify_constraint(enc.G, G0)
        D, (m, a) = closing_and_window(enc.G, enc.tag)
        _, edge_window = closing_and_window(enc.G)
        dec = SlidingDecoder(enc, m, a)
        runs = [simulate(enc, dec, G0, q) for _ in range(reps)]
        us = [r[3] for r in runs]
        ok = check_encoder_shape(enc, q) and cert and D < INF and all(r[0] and r[1] for r in runs)
        print(f"{base:45s} states={enc.G.n:3d} D={D} tag window=({m},{a}) "
              f"edge window={edge_window} certified={ok} "
              f"worst={max(r[2] for r in runs)} us/block median={statistics.median(us):.2f} max={max(us):.2f}",
              flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "--help"
    if command == "tables":
        main(sys.argv[2] if len(sys.argv) > 2 else "tables")
    elif command == "study":
        study(sys.argv[2] if len(sys.argv) > 2 else "tables")
    elif command == "figure":
        for r in comparison_figure(*sys.argv[2:4]):
            print(r)
    elif command == "timing":
        timing(sys.argv[2] if len(sys.argv) > 2 else "encoders")
    elif command in ("-h", "--help", "help"):
        print(__doc__.strip())
    else:
        sys.exit(f"unknown command {command!r}; use tables, study, figure, timing or --help")
