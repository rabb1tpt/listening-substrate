"""Tables + figure for battery-02 from results/slow_effects/analysis_results.json (presentation only, not frozen)."""
import os, sys, json, csv
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..'))
RES = os.path.join(HERE, '..', 'results', 'slow_effects')
J = json.load(open(os.path.join(RES, 'analysis_results.json'))); T = J['tags']
B = ['habituation', 'sensitization', 'association', 'anticipation']
U = dict(habituation='PLV', sensitization='PLV', association='PLV', anticipation='rad/s')
def fp(p): return f'{p:.1e}' if p < 0.001 else f'{p:.3f}'
def sval(tag):
    if tag == 'main_s1': return 1.0
    if tag.startswith('sweep_s'): return float(tag[7:])
    return None
sweep_tags = sorted([t for t in T if t.startswith('sweep_s')], key=sval)
L = [f"alpha = {J['alpha']:.1e} (0.05/108, kept for every family). Effects in PLV (anticipation rad/s). 'unc' = same slow effects, no links. 'fast' = battery-01 fast-only model, same seeds. g = Hedges g vs uncoupled. YES = present under the frozen rule.", '']
# 1 main
L += ['## 1. Nominal strength (s = 1), all regimes, all substrates', '']
rows = T['main_s1']['rows']
for reg in ['R1_page', 'R2_strong', 'R3_strong_noisy']:
    L += [f'### {reg}', '', '| substrate | transmission | ' + ' | '.join(B) + ' |', '|' + '---|' * 6]
    for sub in dict.fromkeys(r['substrate'] for r in rows):
        rs = {r['behaviour']: r for r in rows if r['regime'] == reg and r['substrate'] == sub}
        if not rs: continue
        cells = [f"{'YES' if rs[b]['present'] else 'no'}; {rs[b]['effect']:+.3f} (unc {rs[b]['effect_uncoupled']:+.3f}, fast {rs[b]['effect_fast']:+.3f}); g {rs[b]['g_vs_uncoupled']:+.2f}; p {fp(rs[b]['p_one'])}" for b in B]
        L.append(f"| {sub} | {rs[B[0]]['transmission']:.3f} | " + ' | '.join(cells) + ' |')
    L.append('')
# 2 sweep summary
L += ['## 2. Strength sweep: number of substrates with a behaviour present (R2, 7 substrates)', '', '| s | ' + ' | '.join(B) + ' | substrates that pass |', '|---|---|---|---|---|---|']
lowest = {b: None for b in B}
allT = [('main_s1', 1.0)] + [(t, sval(t)) for t in sweep_tags]
for tag, s in sorted(allT, key=lambda x: x[1]):
    rs = [r for r in T[tag]['rows'] if r['regime'] == 'R2_strong' and r['substrate'] in ('cube8', 'fire24', 'earth24', 'air48', 'random24-a', 'random24-b', 'random24-c')]
    cnt = {b: sum(r['present'] for r in rs if r['behaviour'] == b) for b in B}
    for b in B:
        if cnt[b] and lowest[b] is None: lowest[b] = s
    names = sorted({f"{r['substrate']}:{r['behaviour'][:4]}" for r in rs if r['present']})
    L.append(f'| {s:g} | ' + ' | '.join(f'{cnt[b]}/7' for b in B) + ' | ' + (', '.join(names) or '-') + ' |')
L += ['', 'Lowest swept s at which each behaviour passes in at least one R2 substrate: ' + '; '.join(f"{b} {('s=%g' % lowest[b]) if lowest[b] else 'never (up to s=100)'}" for b in B), '']
# 2b effect table R2
L += ['## 3. R2 effect sizes by strength (mean index; YES marks a pass; fast = s 0)', '']
for b in B:
    L += [f'### {b} ({U[b]})', '', '| substrate | fast (s=0) | ' + ' | '.join(f's={s:g}' for _, s in sorted(allT, key=lambda x: x[1])) + ' |', '|' + '---|' * (2 + len(allT))]
    for sub in ['cube8', 'fire24', 'earth24', 'air48', 'random24-a', 'random24-b', 'random24-c']:
        cells = []; fast = None
        for tag, s in sorted(allT, key=lambda x: x[1]):
            r = [r for r in T[tag]['rows'] if r['regime'] == 'R2_strong' and r['substrate'] == sub and r['behaviour'] == b]
            if not r: cells.append('-'); continue
            r = r[0]; fast = r['effect_fast']
            cells.append(f"{r['effect']:+.3f}{' YES' if r['present'] else ''} (g {r['g_vs_uncoupled']:+.1f}; unc {r['effect_uncoupled']:+.3f})")
        L.append(f"| {sub} | {fast:+.3f} | " + ' | '.join(cells) + ' |')
    L.append('')
# 4 R1/R3 high s
L += ['## 4. R1 and R3 at s = 10 and 100: passes', '', '| tag | regime | passing cells |', '|---|---|---|']
for tag in sweep_tags:
    for reg in ['R1_page', 'R3_strong_noisy']:
        rs = [r for r in T[tag]['rows'] if r['regime'] == reg]
        if rs: L.append(f"| {tag} | {reg} | " + (', '.join(f"{r['substrate']}:{r['behaviour']} ({r['effect']:+.3f}, g {r['g_vs_uncoupled']:+.1f})" for r in rs if r['present']) or 'none') + ' |')
L.append('')
# 5 plato vs random
L += ['## 5. Plato vs random (two-sided permutation, alpha 0.05/12 per regime)', '', '| tag | regime | behaviour | comparison | diff | g | p | significant |', '|---|---|---|---|---|---|---|---|']
nsig = 0; ncmp = 0
for tag, s in sorted(allT, key=lambda x: x[1]):
    for c in T[tag]['plato_vs_random']:
        ncmp += 1; nsig += c['significant']
        if c['regime'] == 'R2_strong' or c['significant']:
            L.append(f"| {tag} | {c['regime']} | {c['behaviour']} | {c['comparison']} | {c['diff']:+.4f} | {c['g']:+.2f} | {fp(c['p'])} | {'YES' if c['significant'] else 'no'} |")
L += ['', f'{nsig} of {ncmp} Plato-vs-random comparisons significant across main and sweep tags (R2 rows listed; any significant row from other regimes also listed).', '']
# 6 other stages
def stage_table(prefix, title):
    tags = sorted(t for t in T if t.startswith(prefix))
    if not tags: return
    L.extend([f'## {title}', '', '| tag | substrate | behaviour | effect | unc | fast | g | p | present |', '|---|---|---|---|---|---|---|---|---|'])
    for t in tags:
        for r in T[t]['rows']: L.append(f"| {t} | {r['substrate']} | {r['behaviour']} | {r['effect']:+.3f} | {r['effect_uncoupled']:+.3f} | {r['effect_fast']:+.3f} | {r['g_vs_uncoupled']:+.2f} | {fp(r['p_one'])} | {'YES' if r['present'] else 'no'} |")
    L.append('')
stage_table('warm_', '6. Warm-up (R2, s = 10, time since power-on t_on = 0, 300, 10800 s; 1800 s is in the sweep)')
stage_table('sign_', '7. alphaT sign flipped (R2, s = 10)')
stage_table('abl_', '8. Ablation: one slow component at a time (R2)')
# secondary indices for fire/earth at R2
L += ['## 9. Secondary indices (R2, real, means)', '', '| tag | substrate | transmission | recovery | dishab | sens_0.2 | sens_2 | sens_10 | assoc_0.5 | assoc_5 | assoc_20 |', '|---|---|---|---|---|---|---|---|---|---|---|']
for tag, s in sorted(allT, key=lambda x: x[1]):
    for sc in T[tag]['secondary']:
        if sc['regime'] == 'R2_strong' and sc['substrate'] in ('fire24', 'earth24', 'cube8'):
            L.append(f"| {tag} | {sc['substrate']} | " + ' | '.join(f"{sc[k]:+.3f}" for k in ['transmission', 'recovery', 'dishabituation', 'sens_0.2', 'sens_2.0', 'sens_10.0', 'assoc_0.5', 'assoc_5.0', 'assoc_20.0']) + ' |')
open(os.path.join(RES, 'slow_table.md'), 'w').write('\n'.join(L) + '\n')
allrows = [r for t in T for r in T[t]['rows']]
keys = sorted({k for r in allrows for k in r})
with open(os.path.join(RES, 'slow_table.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(allrows)
# figure
fig, axes = plt.subplots(2, 4, figsize=(20, 9.5))
svals = [0.0] + [s for _, s in sorted(allT, key=lambda x: x[1])]
groups = [('fire24', 'r', ['fire24']), ('earth24', 'g', ['earth24']), ('random24 (a-c mean)', 'b', ['random24-a', 'random24-b', 'random24-c']), ('cube8', 'k', ['cube8']), ('air48', 'm', ['air48'])]
for ax, b in zip(axes[0], B):
    for name, col, subs in groups:
        ys = []; ux = []
        for s in svals:
            vals = []; vu = []
            for tag, ss in allT:
                if ss != (s if s else None) and not (s == 0): continue
            ys.append(None)
        ys = []; ucs = []
        for s in svals:
            if s == 0:
                vv = [r['effect_fast'] for r in T['main_s1']['rows'] if r['regime'] == 'R2_strong' and r['behaviour'] == b and r['substrate'] in subs]
                uu = [0.0] * len(vv)
            else:
                tag = [t for t, ss in allT if ss == s][0]
                rr = [r for r in T[tag]['rows'] if r['regime'] == 'R2_strong' and r['behaviour'] == b and r['substrate'] in subs]
                vv = [r['effect'] for r in rr]; uu = [r['effect_uncoupled'] for r in rr]
            ys.append(np.mean(vv)); ucs.append(np.mean(uu))
        xs = [0.1 if s == 0 else s for s in svals]
        ax.plot(xs, ys, color=col, marker='o', ms=4, label=name)
    ax.axhline(0.03 if b != 'anticipation' else 1.0, color='grey', ls='--', lw=0.8); ax.axhline(0, color='grey', lw=0.5)
    ax.set_xscale('log'); ax.set_xlabel('slow-effect strength s (leftmost point = fast-only)'); ax.set_ylabel(f'{b} index ({U[b]})'); ax.set_title(f'{b} (R2): dashed = minimum effect for a pass', fontsize=9)
    if b == 'habituation': ax.legend(fontsize=7)
# pass count heatmap
ax = axes[1][0]
ss = sorted(allT, key=lambda x: x[1]); M = np.zeros((len(ss), 4))
for i, (tag, s) in enumerate(ss):
    for j, b in enumerate(B):
        M[i, j] = sum(r['present'] for r in T[tag]['rows'] if r['regime'] == 'R2_strong' and r['behaviour'] == b and r['substrate'] in ('cube8', 'fire24', 'earth24', 'air48', 'random24-a', 'random24-b', 'random24-c'))
ax.imshow(M, cmap='Reds', vmin=0, vmax=7, aspect='auto')
for i in range(M.shape[0]):
    for j in range(4): ax.text(j, i, int(M[i, j]), ha='center', va='center')
ax.set_xticks(range(4)); ax.set_xticklabels(['habit.', 'sens.', 'assoc.', 'antic.']); ax.set_yticks(range(len(ss))); ax.set_yticklabels([f's={s:g}' for _, s in ss]); ax.set_title('R2: substrates (of 7) passing the frozen rule', fontsize=9)
# fire vs earth difference
ax = axes[1][1]
for b, col in zip(B[:3], ['C0', 'C1', 'C2']):
    xs = []; ys = []
    for tag, s in ss:
        c = [c for c in T[tag]['plato_vs_random'] if c['regime'] == 'R2_strong' and c['behaviour'] == b and c['comparison'] == 'fire24 vs earth24']
        if c: xs.append(s); ys.append(c[0]['g'])
    ax.plot(xs, ys, marker='o', color=col, label=b)
ax.axhline(0, color='grey', lw=0.5); ax.set_xscale('log'); ax.set_xlabel('s'); ax.set_ylabel("Hedges g, fire24 minus earth24"); ax.set_title('Fire vs earth (R2; significant needs p<0.0042)', fontsize=9); ax.legend(fontsize=7)
ax = axes[1][2]
for b, col in zip(B[:3], ['C0', 'C1', 'C2']):
    xs = []; ys = []
    for tag, s in ss:
        c = [c for c in T[tag]['plato_vs_random'] if c['regime'] == 'R2_strong' and c['behaviour'] == b and c['comparison'] == 'fire24 vs random24 pooled']
        c2 = [c for c in T[tag]['plato_vs_random'] if c['regime'] == 'R2_strong' and c['behaviour'] == b and c['comparison'] == 'earth24 vs random24 pooled']
        if c and c2: xs.append(s); ys.append((c[0]['g'] + c2[0]['g']) / 2)
    ax.plot(xs, ys, marker='o', color=col, label=b)
ax.axhline(0, color='grey', lw=0.5); ax.set_xscale('log'); ax.set_xlabel('s'); ax.set_ylabel('mean Hedges g, (fire, earth) minus random24'); ax.set_title('Plato vs random (R2)', fontsize=9); ax.legend(fontsize=7)
# ablation / warmup bars
ax = axes[1][3]
labs = []; vals = []
for t in sorted(x for x in T if x.startswith('abl_')):
    for r in T[t]['rows']:
        if r['substrate'] == 'fire24' and r['behaviour'] in ('habituation', 'sensitization', 'association'):
            labs.append(t.replace('abl_', '')[:12] + '\n' + r['behaviour'][:5]); vals.append(r['g_vs_uncoupled'])
if vals:
    ax.bar(range(len(vals)), vals); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=5, rotation=90); ax.set_ylabel('Hedges g vs uncoupled (fire24)'); ax.set_title('Ablation: one component at a time (fire24, R2)', fontsize=9)
else: ax.axis('off')
fig.suptitle('Slow classical effects added to the phase model (battery-02, software track). Shows what ordinary physics can produce; NOT evidence of ingress.', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'slow_summary.png'), dpi=120)
print('ok', 'lowest', lowest)
