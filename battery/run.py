"""Run every substrate x network kind x regime x protocol; save raw PLV / velocity arrays.
Usage: python run.py [n_procs]   (writes raw/<regime>__<substrate>__<kind>.npz)
"""
import os, sys, time, itertools
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from bsim import SUBSTRATES, REGIMES, network_stack, simulate
from protocols import PROTOCOLS

OUT = os.path.join(os.path.dirname(__file__), 'raw')

def job(args):
    reg, sub, kind = args
    f = os.path.join(OUT, f'{reg}__{sub}__{kind}.npz')
    if os.path.exists(f): return f
    t0 = time.time()
    K, sigma = REGIMES[reg]
    W, s1, s2, resp = network_stack(sub, kind, seed=1000 + SUBSTRATES.index(sub))
    n = W.shape[1]
    res = {}
    for pi, (pname, mk) in enumerate(PROTOCOLS.items()):
        plv, v = simulate(W, s1, s2, resp, mk(), K, sigma, seed=777 * n + pi)  # same seed for all substrates of size n
        res[pname + '_plv'] = plv; res[pname + '_vel'] = v
    np.savez_compressed(f, **res)
    print(f'{reg} {sub} {kind} {time.time() - t0:.0f}s', flush=True)
    return f

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    jobs = list(itertools.product(REGIMES, SUBSTRATES, ['real', 'uncoupled', 'shuffled']))
    jobs.sort(key=lambda j: j[1] != 'air48')    # slowest first
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for _ in p.imap_unordered(job, jobs): pass
