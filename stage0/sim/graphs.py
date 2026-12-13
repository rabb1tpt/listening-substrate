"""Coupling graphs for Stage 0 boards.

Reuses the construction from /workspace/plato-forms/check.py: one cell per
elementary triangle of Plato's solids (Timaeus 53C-57D, as on
https://www.rabb1t.pt/static/plato-triangles/), linked when two triangles share
a full edge, with conductance proportional to the shared edge length and
normalised so the mean total conductance per cell is 1 (the Page's build rule).
"""
import collections, math
import numpy as np
import networkx as nx

TET = [(0,1,2),(0,3,1),(0,2,3),(1,3,2)]
CUBE = [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
EQ = dict(centre_vertex=1/math.sqrt(3), centre_mid=1/(2*math.sqrt(3)), half_edge=0.5)
SQ = dict(leg=1/math.sqrt(2), hyp=1.0)

def triangle_graph(faces):
    G = nx.Graph(); ec = collections.defaultdict(list)
    for fi, f in enumerate(faces):
        if len(f) == 3:
            for i in range(3):
                p = (fi, 2*i); m = (fi, 2*i+1); nm = (fi, 2*((i+1) % 3)+1)
                G.add_edge(p, m, l=EQ['centre_vertex'])
                G.add_edge(p, nm, l=EQ['centre_mid'])
                u, v = f[i], f[(i+1) % 3]
                ec[(frozenset((u, v)), u)].append(p)
                ec[(frozenset((u, v)), v)].append(nm)
        else:
            for i in range(4):
                G.add_edge((fi, i), (fi, (i+1) % 4), l=SQ['leg'])
                u, v = f[i], f[(i+1) % 4]
                ec[(frozenset((u, v)), None)].append((fi, i))
    for k, cs in ec.items():
        assert len(cs) == 2
        G.add_edge(cs[0], cs[1], l=(EQ['half_edge'] if len(faces[0]) == 3 else SQ['hyp']))
    return G

def cube8():
    """The 8-vertex cube used in the medium stage: equal links on the 12 cube edges."""
    G = nx.cubical_graph()
    for a, b in G.edges: G[a][b]['l'] = 1.0
    return G

def random24(seed):
    G = nx.random_regular_graph(3, 24, seed=seed)
    while not nx.is_connected(G):
        seed += 1000; G = nx.random_regular_graph(3, 24, seed=seed)
    for a, b in G.edges: G[a][b]['l'] = 1.0
    return G

def weight_matrix(G):
    """Return (W, nodes): W[i,j] = normalised conductance, mean row sum 1."""
    nodes = sorted(G.nodes, key=str)
    idx = {n: i for i, n in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)))
    for a, b, d in G.edges(data=True):
        W[idx[a], idx[b]] = W[idx[b], idx[a]] = d['l']
    W /= W.sum() / len(nodes)
    return W, nodes

def farthest_pair(G):
    nodes = sorted(G.nodes, key=str)
    d = dict(nx.all_pairs_shortest_path_length(G))
    best = max(((d[a][b], i, j) for i, a in enumerate(nodes) for j, b in enumerate(nodes)))
    return best[1], best[2], best[0]

BOARDS = {
    'cube8': cube8,
    'fire24': lambda: triangle_graph(TET),
    'earth24': lambda: triangle_graph(CUBE),
    'random24': lambda: random24(7),
}
