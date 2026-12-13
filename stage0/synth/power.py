"""Step 3: power, false positives and confounds, using the frozen analysis functions.

The labels are coded at random each repetition (X = open or tin), as in the real workflow.
Outputs: results/power.csv, results/confounds.csv, results/confounds.md, results/power_curve.png
"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from analysis.analysis import paired_test, adjusted_test
from synth.blocks import simulate

OUT = os.path.join(os.path.dirname(__file__), '..', 'results')
REPS = int(os.environ.get('REPS', 1000))
BOARD = os.environ.get('BOARD', 'fire24')
surf = json.load(open(os.path.join(OUT, 'surfaces.json')))[BOARD]

def one_rep(rng, weeks, **kw):
    d = simulate(rng, weeks, surf, **kw)
    x_is_open = rng.integers(0, 2) == 1
    is_x = d['is_open'] if x_is_open else ~d['is_open']
    resid = d['acc_obs'] - d['acc_sim']
    p = paired_test(resid, is_x, d['pair']); a = adjusted_test(resid, is_x, d['temp'], d['vbat'], d['t_days'])
    return p, a

def rates(weeks, reps, seed, **kw):
    rng = np.random.default_rng(seed)
    pf = ps = af = as_ = 0; est_p = []; est_a = []; se_p = []
    for _ in range(reps):
        p, a = one_rep(rng, weeks, **kw)
        pf += p['flag']; ps += p['significant']; af += a['flag']; as_ += a['significant']
        se_p.append(p['se'])
    return dict(plain_flag=pf/reps, plain_sig=ps/reps, adj_flag=af/reps, adj_sig=as_/reps, se_plain=float(np.median(se_p)))

def mde(effects, power, target=0.8):
    for i in range(1, len(effects)):
        if power[i-1] < target <= power[i]:
            return effects[i-1] + (target - power[i-1]) * (effects[i] - effects[i-1]) / (power[i] - power[i-1])
    return float('nan')

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    effects = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05]
    weeks_list = [2, 4, 6, 8]
    rows = []; summary = {}
    for wk in weeks_list:
        for i, ef in enumerate(effects):
            r = rates(wk, REPS, 1000 + 37*wk + i, effect=ef)
            rows.append(dict(weeks=wk, effect=ef, **r))
            print('weeks', wk, 'effect', ef, r, flush=True)
    # noise-sensitivity: all noise guesses tripled, 4 weeks
    for i, ef in enumerate(effects):
        r = rates(4, REPS, 5000 + i, effect=ef, noise_scale=3.0)
        rows.append(dict(weeks='4 (noise x3)', effect=ef, **r))
    with open(os.path.join(OUT, 'power.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for wk in weeks_list + ['4 (noise x3)']:
        rr = [r for r in rows if r['weeks'] == wk]
        summary[str(wk)] = dict(
            mde_plain=mde(effects, [r['plain_flag'] for r in rr]), mde_adjusted=mde(effects, [r['adj_flag'] for r in rr]),
            mde_plain_sig_only=mde(effects, [r['plain_sig'] for r in rr]), mde_adjusted_sig_only=mde(effects, [r['adj_sig'] for r in rr]),
            fp_plain=rr[0]['plain_flag'], fp_adjusted=rr[0]['adj_flag'], fp_plain_sig_only=rr[0]['plain_sig'], fp_adjusted_sig_only=rr[0]['adj_sig'],
            se_plain=rr[0]['se_plain'])
    # confounds at zero true effect, 4 weeks
    scen = [('none', {}),
            ('tin 2 C warmer', dict(dT_tin=2.0)),
            ('tin 5 C warmer', dict(dT_tin=5.0)),
            ('battery sag, unregulated, swaps at tin', dict(battery='unregulated', swap_on_tin=True)),
            ('both (5 C + sag)', dict(dT_tin=5.0, battery='unregulated', swap_on_tin=True))]
    crow = []
    for j, (name, kw) in enumerate(scen):
        r = rates(4, max(REPS, 1000), 9000 + j, effect=0.0, **kw)
        crow.append(dict(scenario=name, **r)); print(name, r, flush=True)
    with open(os.path.join(OUT, 'confounds.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
    with open(os.path.join(OUT, 'confounds.md'), 'w') as f:
        f.write('| Scenario (true effect 0, 4 weeks) | plain: flagged | plain: p<0.025 only | adjusted: flagged | adjusted: p<0.025 only |\n|---|---|---|---|---|\n')
        for r in crow:
            f.write(f"| {r['scenario']} | {r['plain_flag']:.3f} | {r['plain_sig']:.3f} | {r['adj_flag']:.3f} | {r['adj_sig']:.3f} |\n")
    summary['confounds'] = crow; summary['board'] = BOARD; summary['reps'] = REPS
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=2)
    # plot
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for wk in weeks_list:
        rr = [r for r in rows if r['weeks'] == wk]
        ax[0].plot(effects, [r['plain_flag'] for r in rr], marker='o', label=f'{wk} weeks ({wk*14} pairs)')
        ax[1].plot(effects, [r['plain_sig'] for r in rr], marker='o', label=f'{wk} weeks')
    rr = [r for r in rows if r['weeks'] == '4 (noise x3)']
    ax[0].plot(effects, [r['plain_flag'] for r in rr], ls='--', color='gray', label='4 weeks, noise guesses x3')
    ax[1].plot(effects, [r['plain_sig'] for r in rr], ls='--', color='gray', label='4 weeks, noise x3')
    for a_, t in zip(ax, ['Card rule: p<0.025 AND |D|>=0.02', 'Significance only: p<0.025']):
        a_.axhline(0.8, color='k', lw=0.6, ls=':'); a_.axvline(0.02, color='k', lw=0.6, ls=':')
        a_.set_title(t); a_.set_xlabel('injected open-minus-tin effect (accuracy)'); a_.grid(alpha=0.3)
    ax[0].set_ylabel('power (fraction of runs flagged)'); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
    fig.suptitle(f'Stage 0A simulated power, board {BOARD}, 6-hour blocks, {REPS} repetitions per point (method rehearsal, not evidence)', fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, 'power_curve.png'), dpi=130)
    print(json.dumps({k: v for k, v in summary.items() if k != 'confounds'}, indent=2))
