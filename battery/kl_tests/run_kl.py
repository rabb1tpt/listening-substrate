"""Runs for the kl-tests. Usage:
  python run_kl.py grammar|density|lesion|multiples [n_procs] [--dt 0.0005] [--method heun] [--only key1,key2]
Writes battery/raw_kl/<test>[__dt..__method]/<key>.npz (git-ignored). Seeds are new (none used in battery-01/02).
"""
import os, sys, time, math, itertools, json, argparse
from multiprocessing import Pool
import numpy as np
import networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from klsim import (simulate_seq, simulate_battery, simulate_free, graph_W, lesion_W, substrate_graph, io_cells,
                   shuffled, REGIMES, SUBSTRATES, AMP, DET)
from stimuli import grammar_set, rule_density_set, IOI
sys.path.insert(0, os.path.join(HERE, '..'))
from protocols import PROTOCOLS

RAW = os.path.join(HERE, '..', 'raw_kl')
N_IND = 16
KINDS = ['real', 'uncoupled', 'shuffled']
SYM_DET = 2 * math.pi * np.array([-8.0, -4.0, 0.0, 4.0, 8.0])   # rad/s, symbols T P S X V
MAXLEN = 9; SLOT = 300; TONE = 250; SETTLE = 1000; ENDW = 300      # ms
LES_FORMS = ['cube8', 'fire24']; N_REWIRED = 10
MULT_K = [20.0, 40.0, 80.0, 150.0]; MULT_SIGMA = 0.25; MULT_IND, MULT_IC, MULT_REWIRED = 8, 8, 39

def eps_for(n, seed, n_ind=N_IND):
    return np.random.default_rng(seed).normal(0, 0.005, (n_ind, n))

def stack_W(sub, kind, n_ind, seed):
    G = substrate_graph(sub); W0 = graph_W(G)
    if kind == 'real': return W0, G
    if kind == 'uncoupled': return np.zeros_like(W0), G
    rng = np.random.default_rng(seed)
    return np.stack([graph_W(shuffled(G, rng)) for _ in range(n_ind)]), G

# ---------------- test 1: grammar ----------------
def grammar_job(a):
    reg, sub, kind, dt, method, out = a
    f = os.path.join(out, f'{reg}__{sub}__{kind}.npz')
    if os.path.exists(f): return f
    t0 = time.time(); K, sigma = REGIMES[reg]
    items = grammar_set(3, MAXLEN); J = len(items); n_trial = 2
    Wk, G = stack_W(sub, kind, N_IND, seed=91000 + SUBSTRATES.index(sub)); n = G.number_of_nodes()
    s1, s2, resp = io_cells(G)
    ind = np.repeat(np.arange(N_IND), n_trial * J); trial = np.tile(np.repeat(np.arange(n_trial), J), N_IND); item = np.tile(np.arange(J), N_IND * n_trial)
    M = ind.size; T = SETTLE + MAXLEN * SLOT + ENDW
    sym = -np.ones((M, T), np.int8); mask = np.zeros((M, T), bool)
    for j, it in enumerate(items):
        s = it['seq']; start = SETTLE + (MAXLEN - len(s)) * SLOT
        rows = item == j
        for q, ch in enumerate(s):
            sym[rows, start + q * SLOT: start + q * SLOT + TONE] = 'TPSXV'.index(ch)
        mask[rows, start: SETTLE + MAXLEN * SLOT] = True
    eps = eps_for(n, 92000 + n)[ind]
    W = Wk if Wk.ndim == 2 else Wk[ind]
    o = simulate_seq(W, s1, resp, sym, mask, (SETTLE + MAXLEN * SLOT, T), SYM_DET, AMP['test'], K, sigma, eps, seed=93000 + n, dt=dt, method=method)
    np.savez_compressed(f, ind=ind, trial=trial, item=item, secs=time.time() - t0, **o)
    print(f'grammar {reg} {sub} {kind} {time.time() - t0:.0f}s', flush=True); return f

# ---------------- test 2: rule density ----------------
def density_job(a):
    reg, sub, kind, dt, method, out = a
    f = os.path.join(out, f'{reg}__{sub}__{kind}.npz')
    if os.path.exists(f): return f
    t0 = time.time(); K, sigma = REGIMES[reg]
    items = rule_density_set(); J = len(items)
    Wk, G = stack_W(sub, kind, N_IND, seed=94000 + SUBSTRATES.index(sub)); n = G.number_of_nodes()
    s1, s2, resp = io_cells(G)
    ind = np.repeat(np.arange(N_IND), J); item = np.tile(np.arange(J), N_IND); M = ind.size
    PULSE = 100; total = int(round(sum(IOI[c] for c in items[0]['seq']) * 1000))
    T = SETTLE + total + PULSE + 500
    sym = -np.ones((M, T), np.int8); mask = np.zeros((M, T), bool)
    for j, it in enumerate(items):
        rows = item == j; ons = SETTLE + np.concatenate([[0], np.cumsum([int(round(IOI[c] * 1000)) for c in it['seq']])])
        for t_on in ons: sym[rows, t_on:t_on + PULSE] = 0
        mask[rows, SETTLE:SETTLE + total + PULSE] = True
    eps = eps_for(n, 95000 + n)[ind]
    W = Wk if Wk.ndim == 2 else Wk[ind]
    o = simulate_seq(W, s1, resp, sym, mask, (SETTLE + total + PULSE, T), np.array([DET[0]]), AMP['strong'], K, sigma, eps, seed=96000 + n, dt=dt, method=method)
    np.savez_compressed(f, ind=ind, item=item, secs=time.time() - t0, **o)
    print(f'density {reg} {sub} {kind} {time.time() - t0:.0f}s', flush=True); return f

# ---------------- test 3: lesions ----------------
def lesion_variants(form):
    """Deterministic list of (key, W) for one form: intact, every single-edge cut, every single-cell isolation, uncoupled,
    and the random-lesion null: N_REWIRED degree-preserving rewirings (links' lengths shuffled), each intact + 3 random edge cuts + 1 random cell isolation."""
    G = substrate_graph(form); nodes = sorted(G.nodes, key=str); idx = {v: i for i, v in enumerate(nodes)}
    W0 = graph_W(G); out = [('intact', W0), ('uncoupled', np.zeros_like(W0))]
    for a, b in sorted(G.edges, key=lambda e: tuple(sorted((idx[e[0]], idx[e[1]])))):
        i, j = sorted((idx[a], idx[b])); out.append((f'edge{i}-{j}', lesion_W(G, 'edge', (i, j))))
    for i in range(len(nodes)): out.append((f'node{i}', lesion_W(G, 'node', i)))
    rng = np.random.default_rng(97000 + LES_FORMS.index(form))
    for r in range(N_REWIRED):
        H = shuffled(G, rng); Wr = graph_W(H); out.append((f'rw{r}-intact', Wr))
        E = np.array(np.nonzero(np.triu(Wr))).T
        for e in rng.choice(len(E), 3, replace=False):
            i, j = E[e]; Wl = Wr.copy(); Wl[i, j] = Wl[j, i] = 0.0; out.append((f'rw{r}-edge{i}-{j}', Wl))
        c = int(rng.integers(len(nodes))); Wl = Wr.copy(); Wl[c, :] = 0; Wl[:, c] = 0; out.append((f'rw{r}-node{c}', Wl))
    return out, io_cells(G)

def lesion_job(a):
    reg, form, key, dt, method, out = a
    f = os.path.join(out, f'{reg}__{form}__{key}.npz')
    if os.path.exists(f): return f
    t0 = time.time(); K, sigma = REGIMES[reg]
    V, (s1, s2, resp) = lesion_variants(form); W = dict(V)[key]
    Wm = np.repeat(W[None], 32 * 4, axis=0); n = W.shape[0]
    res = {}
    for pi, (pname, mk) in enumerate(PROTOCOLS.items()):
        plv, v = simulate_battery(Wm, s1, s2, resp, mk(), K, sigma, seed=98000 + 7 * n + pi, dt=dt, method=method)
        res[pname + '_plv'] = plv; res[pname + '_vel'] = v
    np.savez_compressed(f, secs=time.time() - t0, **res)
    print(f'lesion {reg} {form} {key} {time.time() - t0:.0f}s', flush=True); return f

# ---------------- test 5: multiples ----------------
def multiples_job(a):
    K, sub, kind, dt, method, out = a
    f = os.path.join(out, f'K{int(K)}__{sub}__{kind}.npz')
    if os.path.exists(f): return f
    t0 = time.time(); G = substrate_graph(sub); n = G.number_of_nodes()
    eps1 = np.repeat(eps_for(n, 99000 + n, MULT_IND), MULT_IC, axis=0)        # copy c: individual c // 8, initial condition c % 8
    if kind == 'shuffled':
        rng = np.random.default_rng(99500 + SUBSTRATES.index(sub))
        Ws = np.stack([graph_W(shuffled(G, rng)) for _ in range(MULT_REWIRED)])
        W = np.repeat(Ws, eps1.shape[0], axis=0); eps = np.tile(eps1, (MULT_REWIRED, 1))
    else:
        W = graph_W(G) if kind == 'real' else np.zeros((n, n)); eps = eps1
    plv, v = simulate_free(W, eps, K, MULT_SIGMA, seed=99900 + n, dt=dt, method=method)
    np.savez_compressed(f, plv=plv.astype(np.float32), vel=v.astype(np.float32), secs=time.time() - t0)
    print(f'multiples K{K} {sub} {kind} {time.time() - t0:.0f}s', flush=True); return f

def all_jobs(test):
    if test in ('grammar', 'density'):
        return [(r, s, k) for r, s, k in itertools.product(REGIMES, SUBSTRATES, KINDS)]
    if test == 'lesion':
        return [(r, form, key) for r in REGIMES for form in LES_FORMS for key, _ in lesion_variants(form)[0]]
    if test == 'multiples':
        return [(K, s, k) for K in MULT_K for s in SUBSTRATES for k in KINDS]

FN = dict(grammar=grammar_job, density=density_job, lesion=lesion_job, multiples=multiples_job)

def out_dir(test, dt, method):
    tag = test if (dt == 0.001 and method == 'euler') else f'{test}__dt{dt:g}__{method}'
    return os.path.join(RAW, tag)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('test'); ap.add_argument('procs', nargs='?', type=int, default=8)
    ap.add_argument('--dt', type=float, default=0.001); ap.add_argument('--method', default='euler'); ap.add_argument('--only', default='')
    A = ap.parse_args()
    out = out_dir(A.test, A.dt, A.method); os.makedirs(out, exist_ok=True)
    jobs = all_jobs(A.test)
    if A.only:
        keep = set(A.only.split(',')); jobs = [j for j in jobs if '__'.join(map(lambda x: f'K{int(x)}' if isinstance(x, float) else str(x), j)) in keep]
    jobs = [j + (A.dt, A.method, out) for j in jobs]
    jobs.sort(key=lambda j: 'air48' not in str(j[1]) and 'fire24' not in str(j[1]))
    with Pool(A.procs) as p:
        for _ in p.imap_unordered(FN[A.test], jobs): pass
