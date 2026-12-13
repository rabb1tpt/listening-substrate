"""Run the slow-effects battery. Usage: python run_slow.py <stage> [n_procs]; stages: main sweep warmup sign ablation
Writes raw_slow/<tag>/<regime>__<substrate>__<kind>.npz"""
import os, sys, time, itertools, json
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from bsim import SUBSTRATES, REGIMES, network_stack
from protocols import PROTOCOLS
from slowsim import simulate_slow, make_slow
OUT = os.path.join(HERE, '..', 'raw_slow')
SUB7 = ['cube8', 'fire24', 'earth24', 'air48', 'random24-a', 'random24-b', 'random24-c']
SUB4 = ['cube8', 'fire24', 'earth24', 'random24-a']
KINDS = ['real', 'uncoupled', 'shuffled']

def job(args):
    tag, reg, sub, kind, cfg = args
    d = os.path.join(OUT, tag); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f'{reg}__{sub}__{kind}.npz')
    if os.path.exists(f): return f
    t0 = time.time()
    K, sigma = REGIMES[reg]
    W, s1, s2, resp = network_stack(sub, kind, seed=1000 + SUBSTRATES.index(sub))
    n = W.shape[1]; slow = make_slow(**cfg)
    res = {}
    for pi, (pname, mk) in enumerate(PROTOCOLS.items()):
        plv, v = simulate_slow(W, s1, s2, resp, mk(), K, sigma, 777 * n + pi, slow)
        res[pname + '_plv'] = plv; res[pname + '_vel'] = v
    np.savez_compressed(f, **res)
    print(f'{tag} {reg} {sub} {kind} {time.time() - t0:.0f}s', flush=True)
    return f

def jobs_for(stage):
    J = []
    if stage == 'main':
        for reg, sub, kind in itertools.product(REGIMES, SUBSTRATES, KINDS): J.append(('main_s1', reg, sub, kind, dict(s=1.0)))
    elif stage == 'sweep':
        for s in [0.3, 3, 10, 30, 100]:
            for sub, kind in itertools.product(SUB7, KINDS): J.append((f'sweep_s{s:g}', 'R2_strong', sub, kind, dict(s=s)))
        for s in [10, 100]:
            for reg in ['R1_page', 'R3_strong_noisy']:
                for sub, kind in itertools.product(SUB7, KINDS): J.append((f'sweep_s{s:g}', reg, sub, kind, dict(s=s)))
    elif stage == 'warmup':
        for t_on in [0, 300, 10800]:
            for sub, kind in itertools.product(SUB4, ['real', 'uncoupled']): J.append((f'warm_s10_t{t_on}', 'R2_strong', sub, kind, dict(s=10.0, t_on=float(t_on))))
    elif stage == 'sign':
        for sub, kind in itertools.product(SUB4, ['real', 'uncoupled']): J.append(('sign_s10', 'R2_strong', sub, kind, dict(s=10.0, alphaT_sign=-1.0)))
    elif stage == 'ablation':
        import analysis_slow
        s_abl = analysis_slow.ablation_strength()
        print('ablation strength', s_abl, flush=True)
        for comp in ['thermal', 'rail', 'da', 'thresh']:
            for sub, kind in itertools.product(SUB4, ['real', 'uncoupled']): J.append((f'abl_{comp}_s{s_abl:g}', 'R2_strong', sub, kind, dict(s=s_abl, only=(comp,))))
    J.sort(key=lambda j: j[2] != 'air48')
    return J

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    J = jobs_for(sys.argv[1]); print(len(J), 'jobs', flush=True)
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
        for _ in p.imap_unordered(job, J): pass
