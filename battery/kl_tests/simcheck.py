"""FROZEN simulator check for every hit in kl_results.json (prereg_kl.md section 'Simulator check').
For each hit cell: rerun the cell's simulations with (a) dt halved to 0.5 ms (Euler-Maruyama) and (b) the stochastic Heun
integrator at 1 ms, re-analyse that cell with the same frozen code, and call the hit 'survived' only if in BOTH variants
its criteria hold with raw p < 0.05 in place of q (single cell, no family) and its effect keeps its sign and is at least
50 % of the original. Usage: python simcheck.py [n_procs]. Writes results/kl_tests/simcheck.json.
"""
import os, sys, json, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analysis_kl as A
from run_kl import out_dir, RAW
RES = os.path.join(HERE, '..', 'results', 'kl_tests')
VARIANTS = [(0.0005, 'euler'), (0.001, 'heun')]
PY = sys.executable

def hits(J):
    H = []
    for r in J['test1_readout']:
        if r['competent']: H.append(('grammar', 'readout', (r['regime'], r['substrate']), r['readout'], r['dauc_vs_uncoupled']))
    for r in J['test1_zerofit']:
        if r['hit']: H.append(('grammar', 'zerofit', (r['regime'], r['substrate']), r['metric'], r['diff_real'] - r['diff_uncoupled']))
    for r in J['test2_readout']:
        if r['competent']: H.append(('density', 'readout', (r['regime'], r['substrate']), r['readout'], r['drho_vs_uncoupled']))
    for r in J['test2_zerofit']:
        if r['hit']: H.append(('density', 'zerofit', (r['regime'], r['substrate']), r['metric'], r['slope_real'] - r['slope_uncoupled']))
    for r in J['test3']:
        if r.get('release'): H.append(('lesion', r['family'], (r['regime'], r['form'], r['lesion']), r['behaviour'], r['delta']))
    for r in J['test5']:
        if r['multiples']: H.append(('multiples', 'comb' + ('+rewired' if r['form_specific'] else ''), (r['K'], r['substrate']), 'A_diff', r['A_diff_real'] - r['A_diff_comb_null']))
    return H

def keys_for(h):
    test, kind, cell, _, _ = h
    if test in ('grammar', 'density'): return [f'{cell[0]}__{cell[1]}__{k}' for k in ('real', 'uncoupled', 'shuffled')]
    if test == 'multiples': return [f'K{int(cell[0])}__{cell[1]}__{k}' for k in ('real', 'uncoupled', 'shuffled')]
    reg, form, les = cell; ref = 'intact' if not les.startswith('rw') else les.split('-')[0] + '-intact'
    return [f'{reg}__{form}__{k}' for k in (les, ref, 'uncoupled')]

def reanalyse(h, raw, rng):
    test, kind, cell, what, eff0 = h
    if test == 'grammar':
        t1, z1, _ = A.test1(raw, rng, regs=[cell[0]], subs=[cell[1]])
        if kind == 'readout':
            r = [x for x in t1 if x['readout'] == what][0]; eff = r['dauc_vs_uncoupled']
            ok = r['auc_real'] >= A.MIN_AUC and r['p_chance_real'] < .05 and r['p_vs_uncoupled'] < .05 and eff >= A.MIN_DAUC
        else:
            r = [x for x in z1 if x['metric'] == what][0]; eff = r['diff_real'] - r['diff_uncoupled']
            ok = r['p_one'] < .05 and r['p_vs_uncoupled'] < .05 and abs(r['g_vs_uncoupled']) >= A.MIN_G
    elif test == 'density':
        t2, z2 = A.test2(raw, rng, regs=[cell[0]], subs=[cell[1]])
        if kind == 'readout':
            r = [x for x in t2 if x['readout'] == what][0]; eff = r['drho_vs_uncoupled']
            ok = r['rho_real'] >= A.MIN_DRHO and r['p_chance_real'] < .05 and r['p_vs_uncoupled'] < .05 and eff >= A.MIN_DRHO
        else:
            r = [x for x in z2 if x['metric'] == what][0]; eff = r['slope_real'] - r['slope_uncoupled']
            ok = r['p_one'] < .05 and r['p_vs_uncoupled'] < .05 and abs(r['g_vs_uncoupled']) >= A.MIN_G
    elif test == 'lesion':
        t3 = A.test3(raw, rng, regs=[cell[0]], forms=[cell[1]])
        r = [x for x in t3 if x['lesion'] == cell[2] and x['behaviour'] == what][0]; eff = r['delta']
        ok = r['p_up'] < .05 and r['dz'] >= A.MIN_G and r['present_lesioned'] and not r['present_intact'] and eff >= A.BAT_MIN[A.UNITS[what]]
    else:
        r = A.test5(raw, rng, Ks=[cell[0]], subs=[cell[1]])[0]; eff = r['A_diff_real'] - r['A_diff_comb_null']
        ok = r['p_comb'] < .05 and eff >= A.MIN_DARI and r['frac_nontrivial_real'] >= 0.25
        if 'rewired' in kind: ok = ok and r['p_rewired'] < .05
    keep = np.sign(eff) == np.sign(eff0) and abs(eff) >= 0.5 * abs(eff0)
    return dict(ok=bool(ok), effect=float(eff), effect_kept=bool(keep), row=r)

def main():
    procs = sys.argv[1] if len(sys.argv) > 1 else '8'
    J = json.load(open(os.path.join(RES, 'kl_results.json')))
    H = hits(J); out = []
    print('hits to check:', len(H))
    for dt, method in VARIANTS:
        for test in ('grammar', 'density', 'lesion', 'multiples'):
            ks = sorted({k for h in H if h[0] == test for k in keys_for(h)})
            if ks:
                subprocess.run([PY, os.path.join(HERE, 'run_kl.py'), test, procs, '--dt', str(dt), '--method', method, '--only', ','.join(ks)], check=True)
    for h in H:
        rng = np.random.default_rng(20261216)
        res = {}
        for dt, method in VARIANTS:
            res[f'dt{dt:g}_{method}'] = reanalyse(h, out_dir(h[0], dt, method), rng)
        surv = all(v['ok'] and v['effect_kept'] for v in res.values())
        out.append(dict(test=h[0], kind=h[1], cell=list(h[2]), measure=h[3], effect_original=h[4], survived=bool(surv), variants=res))
        print(h[0], h[1], h[2], h[3], 'orig', round(h[4], 4), {k: (v['ok'], round(v['effect'], 4)) for k, v in res.items()}, 'SURVIVED' if surv else 'did not survive', flush=True)
    json.dump(out, open(os.path.join(RES, 'simcheck.json'), 'w'), indent=1, default=float)

if __name__ == '__main__':
    main()
