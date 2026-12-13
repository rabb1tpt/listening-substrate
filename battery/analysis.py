"""FROZEN analysis for battery-01 (committed before any run). Reads raw/*.npz, writes results/.
Indices, criteria and alpha exactly as in protocol.yaml.
"""
import os, sys, glob, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsim import SUBSTRATES, REGIMES

MIN = dict(plv=0.03, velocity=1.0)
G_MIN = 0.5
NPERM = 20000
BEHAVIOURS = ['habituation', 'sensitization', 'association', 'anticipation']
UNITS = dict(habituation='plv', sensitization='plv', association='plv', anticipation='velocity')

def indices(d):
    H = d['HAB_plv'][0]        # (ind, nwin, 2)
    S = d['SENS_plv']; Cn = d['COND_plv']; V = d['ANTIC_vel']
    early = H[:, 1:3, 0].mean(1); late = H[:, 11:13, 0].mean(1)
    out = dict(
        transmission=H[:, 1, 0] - H[:, 0, 0],
        habituation=early - late,
        recovery=H[:, 15, 0] - late,
        dishabituation=H[:, 14, 0] - late,
        hab_retention_3s=early - H[:, 13, 0],
    )
    for i, dl in enumerate([0.2, 2.0, 10.0]):
        out[f'sens_{dl}'] = S[2 * i, :, 1, 0] - S[2 * i + 1, :, 1, 0]
    out['sensitization'] = out['sens_0.2']
    for i, dl in enumerate([0.5, 5.0, 20.0]):
        out[f'assoc_{dl}'] = Cn[0, :, 2 + i, 0] - Cn[1, :, 2 + i, 0]
        out[f'assoc_vs_alone_{dl}'] = Cn[0, :, 2 + i, 0] - Cn[2, :, 2 + i, 0]
        out[f'assoc_cs_{dl}'] = Cn[0, :, 2 + i, 1] - Cn[1, :, 2 + i, 1]
    out['association'] = out['assoc_0.5']
    out['anticipation'] = np.abs(V[0, :, 1] - V[0, :, 0]) - np.abs(V[1, :, 1] - V[1, :, 0])
    return out

def p_one(x, rng):
    m = x.mean(); s = rng.choice([-1.0, 1.0], (NPERM, x.size))
    return (1 + np.sum((s * x).mean(1) >= m)) / (NPERM + 1)

def p_two_sample(x, y, rng, two_sided=False):
    z = np.concatenate([x, y]); n = x.size
    obs = x.mean() - y.mean()
    perm = np.argsort(rng.random((NPERM, z.size)), axis=1)
    zz = z[perm]; diff = zz[:, :n].mean(1) - zz[:, n:].mean(1)
    if two_sided: return (1 + np.sum(np.abs(diff) >= abs(obs))) / (NPERM + 1)
    return (1 + np.sum(diff >= obs)) / (NPERM + 1)

def hedges(x, y):
    sp = np.sqrt(((x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)) / (x.size + y.size - 2))
    g = (x.mean() - y.mean()) / sp if sp > 0 else (np.inf if x.mean() > y.mean() else 0.0)
    return g * (1 - 3 / (4 * (x.size + y.size) - 9))

def main():
    rng = np.random.default_rng(20261213)
    raw = os.path.join(HERE, 'raw'); res_dir = os.path.join(HERE, 'results'); os.makedirs(res_dir, exist_ok=True)
    I = {}
    for f in glob.glob(os.path.join(raw, '*.npz')):
        reg, sub, kind = os.path.basename(f)[:-4].split('__')
        I[(reg, sub, kind)] = indices(np.load(f))
    n_tests = len(REGIMES) * len(SUBSTRATES) * len(BEHAVIOURS)
    alpha = 0.05 / n_tests
    rows = []
    for reg, sub in itertools.product(REGIMES, SUBSTRATES):
        if (reg, sub, 'real') not in I: continue
        r, u, s = I[(reg, sub, 'real')], I[(reg, sub, 'uncoupled')], I[(reg, sub, 'shuffled')]
        responds = r['transmission'].mean() >= MIN['plv']
        for b in BEHAVIOURS:
            x = r[b]
            p1 = p_one(x, rng); pu = p_two_sample(x, u[b], rng); ps = p_two_sample(x, s[b], rng)
            gu, gs = hedges(x, u[b]), hedges(x, s[b])
            present = bool(responds and x.mean() >= MIN[UNITS[b]] and p1 < alpha and pu < alpha and gu >= G_MIN)
            if b == 'habituation':
                present = present and p_one(r['recovery'], rng) < alpha
            if b == 'association':
                present = present and p_one(r['assoc_vs_alone_0.5'], rng) < alpha
            wiring = bool(present and ps < alpha and gs >= G_MIN)
            rows.append(dict(regime=reg, substrate=sub, behaviour=b, responds=bool(responds),
                             transmission=float(r['transmission'].mean()), effect=float(x.mean()),
                             effect_uncoupled=float(u[b].mean()), effect_shuffled=float(s[b].mean()),
                             p_one=p1, p_vs_uncoupled=pu, p_vs_shuffled=ps, g_vs_uncoupled=float(gu), g_vs_shuffled=float(gs),
                             present=present, wiring_specific=wiring))
    # retention / secondary indices (reported, no verdict)
    sec = []
    for (reg, sub, kind), r in sorted(I.items()):
        if kind != 'real': continue
        sec.append(dict(regime=reg, substrate=sub, **{k: float(v.mean()) for k, v in r.items() if k not in BEHAVIOURS}))
    # Plato vs random
    comps = []
    n_comp = len(REGIMES) * len(BEHAVIOURS) * 3
    for reg in REGIMES:
        rand = {b: np.concatenate([I[(reg, f'random24-{c}', 'real')][b] for c in 'abcde' if (reg, f'random24-{c}', 'real') in I]) for b in BEHAVIOURS}
        for b in BEHAVIOURS:
            fire, earth = I[(reg, 'fire24', 'real')][b], I[(reg, 'earth24', 'real')][b]
            for name, x, y in [('fire24 vs earth24', fire, earth), ('fire24 vs random24 pooled', fire, rand[b]), ('earth24 vs random24 pooled', earth, rand[b])]:
                p = p_two_sample(x, y, rng, two_sided=True)
                comps.append(dict(regime=reg, behaviour=b, comparison=name, diff=float(x.mean() - y.mean()), g=float(hedges(x, y)), p=p, significant=bool(p < 0.05 / n_comp)))
    json.dump(dict(alpha=alpha, n_tests=n_tests, rows=rows, secondary=sec, plato_vs_random=comps), open(os.path.join(res_dir, 'battery_results.json'), 'w'), indent=1)
    print('alpha', alpha, 'rows', len(rows))

if __name__ == '__main__':
    main()
