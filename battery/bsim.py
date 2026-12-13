"""Batched simulator for the behaviour battery. Reuses stage0's phase model and graphs.

State theta has shape (C, M, n): C conditions share one M-batch of individuals x trials,
with common random numbers (same initial phases, noise, drive phases) across conditions.
Coupling uses dense per-individual weights W (M, n, n):
  sum_j W_ij sin(th_j - th_i) = cos(th_i) (W sin th)_i - sin(th_i) (W cos th)_i
"""
import math, os, sys
import numpy as np
import networkx as nx
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'stage0'))
from sim.graphs import triangle_graph, TET, CUBE, cube8, random24, weight_matrix
from sim.oscillators import F0

DT = 0.001
OCT = [(0,2,4),(2,1,4),(1,3,4),(3,0,4),(2,0,5),(1,2,5),(3,1,5),(0,3,5)]
AMP = dict(weak=30.0, test=80.0, strong=250.0, kick=300.0)
DET = np.array([2.0, -3.0]) * 2 * math.pi       # drive detuning from f0, rad/s, channels 0 and 1
REGIMES = {'R1_page': (20.0, 0.25), 'R2_strong': (150.0, 0.25), 'R3_strong_noisy': (150.0, 2.0)}
N_IND, N_TRIAL = 32, 4

def substrate_graph(name):
    if name == 'cube8': return cube8()
    if name == 'fire24': return triangle_graph(TET)
    if name == 'earth24': return triangle_graph(CUBE)
    if name == 'air48': return triangle_graph(OCT)
    if name.startswith('random24-'):
        return random24(11 + 'abcde'.index(name[-1]))
    raise KeyError(name)

SUBSTRATES = ['cube8', 'fire24', 'earth24', 'air48'] + ['random24-' + c for c in 'abcde']

def io_cells(G):
    nodes = sorted(G.nodes, key=str); idx = {v: i for i, v in enumerate(nodes)}
    d = dict(nx.all_pairs_shortest_path_length(G))
    ecc = {a: max(d[a].values()) for a in nodes}
    diam = max(ecc.values())
    s1n = [a for a in nodes if ecc[a] == diam][0]
    s2n = sorted(G.neighbors(s1n), key=lambda v: idx[v])[0]
    resp = [idx[b] for b in nodes if d[s1n][b] == diam]
    return idx[s1n], idx[s2n], resp

def shuffled(G, rng):
    H = G.copy()
    E = H.number_of_edges()
    nx.connected_double_edge_swap(H, nswap=5 * E, seed=int(rng.integers(1 << 30)))
    ls = [d['l'] for _, _, d in G.edges(data=True)]
    rng.shuffle(ls)
    for (a, b), l in zip(H.edges, ls): H[a][b]['l'] = l
    return H

def network_stack(name, kind, seed):
    """Returns W (M, n, n), s1, s2, resp. kind in {'real', 'uncoupled', 'shuffled'}."""
    G = substrate_graph(name)
    s1, s2, resp = io_cells(G)
    W0, _ = weight_matrix(G)
    rng = np.random.default_rng(seed)
    if kind == 'real': Ws = [W0] * N_IND
    elif kind == 'uncoupled': Ws = [np.zeros_like(W0)] * N_IND
    else: Ws = [weight_matrix(shuffled(G, rng))[0] for _ in range(N_IND)]
    W = np.repeat(np.stack(Ws), N_TRIAL, axis=0)
    return W, s1, s2, resp

def simulate(W, s1, s2, resp, proto, K, sigma, seed):
    amp, win, nwin = proto['amp'], proto['win'], proto['nwin']   # amp (C,T,2), win (C,T) int
    C, T, _ = amp.shape
    M, n, _ = W.shape
    rng = np.random.default_rng(seed)
    eps = np.repeat(rng.normal(0, 0.005, (N_IND, n)), N_TRIAL, axis=0)     # same individuals for every substrate of size n
    dw = 2 * math.pi * F0 * eps
    th = np.broadcast_to(rng.uniform(0, 2 * math.pi, (M, n)), (C, M, n)).copy()
    phi0 = rng.uniform(0, 2 * math.pi, (M, 2))
    cells = [s1, s2]; resp = np.array(resp)
    acc = np.zeros((C, M, nwin, len(resp), 2), complex)
    vel = np.zeros((C, M, nwin)); cnt = np.zeros((C, nwin))
    sq = sigma * math.sqrt(DT)
    active_amp = amp.any(axis=(0, 2)); active_win = (win >= 0).any(axis=0)
    CH = 2000
    for t in range(T):
        if t % CH == 0:
            xi = rng.standard_normal((min(CH, T - t), M, n))
        s, c = np.sin(th), np.cos(th)
        cpl = c * (W @ s[..., None])[..., 0] - s * (W @ c[..., None])[..., 0]
        d = dw + K * cpl
        phi = DET[None, :] * (t * DT) + phi0                   # (M, 2)
        if active_amp[t]:
            for ch in (0, 1):
                a = amp[:, t, ch]
                if a.any():
                    d[:, :, cells[ch]] += a[:, None] * np.sin(phi[None, :, ch] - th[:, :, cells[ch]])
        step = d * DT + sq * xi[t % CH][None]
        if active_win[t]:
            for ci in range(C):
                w = win[ci, t]
                if w >= 0:
                    rel = th[ci][:, resp][:, :, None] - phi[:, None, :]   # (M, r, 2)
                    acc[ci, :, w] += np.exp(1j * rel)
                    vel[ci, :, w] += (step[ci][:, resp] / DT - dw[:, resp]).mean(-1)
                    cnt[ci, w] += 1
        th += step
    plv = np.abs(acc / np.maximum(cnt, 1)[:, None, :, None, None]).mean(3)   # (C, M, nwin, 2)
    v = vel / np.maximum(cnt, 1)[:, None, :]
    # average trials within individual -> (C, N_IND, nwin, ...)
    plv = plv.reshape(C, N_IND, N_TRIAL, nwin, 2).mean(2)
    v = v.reshape(C, N_IND, N_TRIAL, nwin).mean(2)
    return plv, v
