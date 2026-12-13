"""FROZEN analysis for battery-02 (slow effects). Same indices, criteria, alpha and permutation tests as battery/analysis.py; only the I/O is generalised.
Reads raw_slow/<tag>/*.npz (and battery/raw for the fast-only reference), writes results/slow_effects/analysis_results.json.
"""
import os, sys, glob, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from bsim import SUBSTRATES, REGIMES
import analysis as A
RAW = os.path.join(HERE, '..', 'raw_slow'); FAST = os.path.join(HERE, '..', 'raw')
RES = os.path.join(HERE, '..', 'results', 'slow_effects')
ALPHA = 0.05 / 108
BEHAVIOURS = A.BEHAVIOURS
A.NPERM = 20000

def load_tag(tag):
    I = {}
    for f in glob.glob(os.path.join(RAW, tag, '*.npz')):
        reg, sub, kind = os.path.basename(f)[:-4].split('__')
        I[(reg, sub, kind)] = A.indices(np.load(f))
    return I

def load_fast():
    I = {}
    for f in glob.glob(os.path.join(FAST, '*.npz')):
        reg, sub, kind = os.path.basename(f)[:-4].split('__')
        I[(reg, sub, kind)] = A.indices(np.load(f))
    return I

def analyse_tag(tag, I, fast, rng):
    rows = []
    regs = sorted({k[0] for k in I}); 
    for reg in regs:
        for sub in SUBSTRATES:
            if (reg, sub, 'real') not in I or (reg, sub, 'uncoupled') not in I: continue
            r, u = I[(reg, sub, 'real')], I[(reg, sub, 'uncoupled')]
            sh = I.get((reg, sub, 'shuffled'))
            fr = fast.get((reg, sub, 'real'))
            responds = r['transmission'].mean() >= A.MIN['plv']
            for b in BEHAVIOURS:
                x = r[b]
                p1 = A.p_one(x, rng); pu = A.p_two_sample(x, u[b], rng); gu = A.hedges(x, u[b])
                present = bool(responds and x.mean() >= A.MIN[A.UNITS[b]] and p1 < ALPHA and pu < ALPHA and gu >= A.G_MIN)
                if b == 'habituation': present = present and A.p_one(r['recovery'], rng) < ALPHA
                if b == 'association': present = present and A.p_one(r['assoc_vs_alone_0.5'], rng) < ALPHA
                row = dict(tag=tag, regime=reg, substrate=sub, behaviour=b, responds=bool(responds), transmission=float(r['transmission'].mean()),
                           effect=float(x.mean()), effect_uncoupled=float(u[b].mean()), p_one=p1, p_vs_uncoupled=pu, g_vs_uncoupled=float(gu), present=present)
                if sh is not None:
                    ps = A.p_two_sample(x, sh[b], rng); gs = A.hedges(x, sh[b])
                    row.update(effect_shuffled=float(sh[b].mean()), p_vs_shuffled=ps, g_vs_shuffled=float(gs), wiring_specific=bool(present and ps < ALPHA and gs >= A.G_MIN))
                if fr is not None:
                    row.update(effect_fast=float(fr[b].mean()), delta_vs_fast=float(x.mean() - fr[b].mean()), p_vs_fast=A.p_two_sample(x, fr[b], rng, two_sided=True))
                rows.append(row)
    sec = [dict(regime=k[0], substrate=k[1], **{kk: float(v.mean()) for kk, v in r.items() if kk not in BEHAVIOURS}) for k, r in sorted(I.items()) if k[2] == 'real']
    comps = []
    for reg in regs:
        rc = [c for c in 'abcde' if (reg, f'random24-{c}', 'real') in I]
        if not rc or (reg, 'fire24', 'real') not in I: continue
        rand = {b: np.concatenate([I[(reg, f'random24-{c}', 'real')][b] for c in rc]) for b in BEHAVIOURS}
        n_comp = len(BEHAVIOURS) * 3
        for b in BEHAVIOURS:
            fire, earth = I[(reg, 'fire24', 'real')][b], I[(reg, 'earth24', 'real')][b]
            for name, x, y in [('fire24 vs earth24', fire, earth), ('fire24 vs random24 pooled', fire, rand[b]), ('earth24 vs random24 pooled', earth, rand[b])]:
                p = A.p_two_sample(x, y, rng, two_sided=True)
                comps.append(dict(tag=tag, regime=reg, behaviour=b, comparison=name, n_random=len(rc), diff=float(x.mean() - y.mean()), g=float(A.hedges(x, y)), p=p, significant=bool(p < 0.05 / n_comp)))
    return rows, sec, comps

def ablation_strength():
    """Pre-registered rule: lowest swept s (including main s=1) with any 'present' R2 cell; else 100."""
    f = os.path.join(RES, 'analysis_results.json')
    J = json.load(open(f))
    cand = []
    for tag, d in J['tags'].items():
        if tag.startswith('sweep_s') or tag == 'main_s1':
            s = 1.0 if tag == 'main_s1' else float(tag[len('sweep_s'):])
            if any(r['present'] for r in d['rows'] if r['regime'] == 'R2_strong'): cand.append(s)
    return min(cand) if cand else 100.0

def main(tags=None):
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(20261214)
    fast = load_fast()
    tags = tags or sorted(d for d in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, d)))
    out = dict(alpha=ALPHA, tags={})
    for tag in tags:
        I = load_tag(tag)
        if not I: continue
        rows, sec, comps = analyse_tag(tag, I, fast, rng)
        out['tags'][tag] = dict(rows=rows, secondary=sec, plato_vs_random=comps)
        print(tag, len(rows), 'cells, present:', sum(r['present'] for r in rows), flush=True)
    json.dump(out, open(os.path.join(RES, 'analysis_results.json'), 'w'), indent=1)

if __name__ == '__main__':
    main(sys.argv[1:] or None)
