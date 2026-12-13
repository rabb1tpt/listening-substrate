"""Table + figure from results/battery_results.json and raw/ (not frozen; presentation only)."""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bsim import SUBSTRATES, REGIMES
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
J = json.load(open(os.path.join(RES, 'battery_results.json')))
B = ['habituation', 'sensitization', 'association', 'anticipation']

def fmtp(p): return f'{p:.1e}' if p < 0.001 else f'{p:.3f}'
lines = [f"alpha (Bonferroni over {J['n_tests']} cells) = {J['alpha']:.1e}. Cell = verdict, mean index (vs uncoupled, vs shuffled), p one-sample / vs uncoupled / vs shuffled. Units: PLV, anticipation rad/s.", '']
for reg in REGIMES:
    lines += [f'### {reg}', '', '| substrate | transmission | ' + ' | '.join(B) + ' |', '|' + '---|' * (2 + len(B))]
    for sub in SUBSTRATES:
        rs = {r['behaviour']: r for r in J['rows'] if r['regime'] == reg and r['substrate'] == sub}
        if not rs: continue
        cells = []
        for b in B:
            r = rs[b]
            v = 'YES, wiring-specific' if r['wiring_specific'] else ('YES' if r['present'] else 'no')
            cells.append(f"{v}; {r['effect']:+.3f} ({r['effect_uncoupled']:+.3f}, {r['effect_shuffled']:+.3f}); p {fmtp(r['p_one'])}/{fmtp(r['p_vs_uncoupled'])}/{fmtp(r['p_vs_shuffled'])}")
        lines.append(f"| {sub} | {rs[B[0]]['transmission']:.3f}{'' if rs[B[0]]['responds'] else ' (no response)'} | " + ' | '.join(cells) + ' |')
    lines.append('')
lines += ['### Plato vs random (two-sided permutation)', '', '| regime | behaviour | comparison | diff | g | p | significant |', '|---|---|---|---|---|---|---|']
for c in J['plato_vs_random']:
    lines.append(f"| {c['regime']} | {c['behaviour']} | {c['comparison']} | {c['diff']:+.4f} | {c['g']:+.2f} | {fmtp(c['p'])} | {'yes' if c['significant'] else 'no'} |")
lines += ['', '### Retention and secondary indices (means, real substrates)', '']
keys = ['transmission', 'recovery', 'dishabituation', 'hab_retention_3s', 'sens_0.2', 'sens_2.0', 'sens_10.0', 'assoc_0.5', 'assoc_5.0', 'assoc_20.0', 'assoc_vs_alone_0.5', 'assoc_cs_0.5']
lines += ['| regime | substrate | ' + ' | '.join(keys) + ' |', '|' + '---|' * (2 + len(keys))]
for s in J['secondary']:
    lines.append(f"| {s['regime']} | {s['substrate']} | " + ' | '.join(f"{s[k]:+.3f}" for k in keys) + ' |')
open(os.path.join(RES, 'battery_table.md'), 'w').write('\n'.join(lines) + '\n')
import csv
with open(os.path.join(RES, 'battery_table.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(J['rows'][0].keys())); w.writeheader(); w.writerows(J['rows'])

fig, axes = plt.subplots(1, 4, figsize=(19, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
for ax, reg in zip(axes[:3], REGIMES):
    M = np.full((len(SUBSTRATES), len(B)), np.nan); txt = [[''] * len(B) for _ in SUBSTRATES]
    for i, sub in enumerate(SUBSTRATES):
        for j, b in enumerate(B):
            r = [r for r in J['rows'] if r['regime'] == reg and r['substrate'] == sub and r['behaviour'] == b]
            if not r: continue
            r = r[0]; M[i, j] = np.clip(r['g_vs_uncoupled'], -3, 3)
            txt[i][j] = ('**' if r['wiring_specific'] else ('*' if r['present'] else '')) + f"\n{r['effect']:+.3f}"
    ax.imshow(M, cmap='RdBu_r', vmin=-3, vmax=3, aspect='auto')
    for i in range(len(SUBSTRATES)):
        for j in range(len(B)): ax.text(j, i, txt[i][j], ha='center', va='center', fontsize=7)
    ax.set_xticks(range(len(B))); ax.set_xticklabels(['habit.', 'sensit.', 'assoc.', 'anticip.'])
    ax.set_yticks(range(len(SUBSTRATES))); ax.set_yticklabels(SUBSTRATES, fontsize=8)
    ax.set_title(f'{reg}\ncolour: Hedges g vs uncoupled; * present, ** wiring-specific', fontsize=9)
ax = axes[3]
reg = 'R2_strong'
for sub, kind, st in [('fire24', 'real', 'r-'), ('earth24', 'real', 'g-'), ('random24-a', 'real', 'b-'), ('fire24', 'shuffled', 'k--'), ('fire24', 'uncoupled', 'k:')]:
    f = os.path.join(HERE, 'raw', f'{reg}__{sub}__{kind}.npz')
    if not os.path.exists(f): continue
    H = np.load(f)['HAB_plv'][0][:, :, 0]
    xs = list(range(1, 13)) + [14, 16, 18]
    ax.plot(xs, H[:, [*range(1, 13), 13, 14, 15]].mean(0), st, marker='o', ms=3, label=f'{sub} {kind}')
ax.set_xticks([1, 6, 12, 14, 16, 18]); ax.set_xticklabels(['1', '6', '12', '3s rest', 'dishab', 'recov'])
ax.set_ylabel('response-cell PLV to the tone'); ax.set_title('Habituation protocol, R2_strong (mean of 32 individuals)', fontsize=9); ax.legend(fontsize=7)
fig.suptitle('Behaviour battery, simulated software track (shows "does more than its code says" at most; NOT evidence of ingress)', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'battery_summary.png'), dpi=130)
print('ok')
