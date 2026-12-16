"""Tables + figure from results/kl_tests/kl_results.json and simcheck.json (presentation only, not frozen)."""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results', 'kl_tests')
J = json.load(open(os.path.join(RES, 'kl_results.json')))
SC = json.load(open(os.path.join(RES, 'simcheck.json'))) if os.path.exists(os.path.join(RES, 'simcheck.json')) else None
f3 = lambda x: f'{x:.3f}'
def fp(p): return f'{p:.1e}' if p < 0.001 else f'{p:.3f}'
L = ['# kl-tests results', '', f"Pre-registration: battery/kl_tests/prereg_kl.md. BH families: {J['families']}. Global BH over {J['n_primary_p']} primary p values: min q = {J['global_min_q']:.3f}.", '']
t1 = J['test1_readout']; z1 = J['test1_zerofit']
L += ['## Test 1: unseen regularity (Reber grammar, held-out strings and individuals)', '',
      f"Input baselines (ridge on the string itself, test strings): positional one-hot AUC {J['input_baselines']['input_positional']:.3f}, bigram counts AUC {J['input_baselines']['input_bigram']:.3f}.",
      f"Readout verdicts: {sum(r['competent'] for r in t1)}/{len(t1)} competent, {sum(r['wiring_specific'] for r in t1)} wiring-specific. Zero-fit hits: {sum(r['hit'] for r in z1)}/{len(z1)}.", '',
      '| regime | substrate | readout | AUC real | AUC uncoupled | AUC shuffled | label-null mean | dAUC vs unc | dAUC vs shuf | q chance | q vs unc | q vs shuf | verdict |', '|' + '---|' * 13]
for r in t1:
    v = 'wiring-specific' if r['wiring_specific'] else ('competent' if r['competent'] else 'no')
    L.append(f"| {r['regime']} | {r['substrate']} | {r['readout']} | {f3(r['auc_real'])} | {f3(r['auc_uncoupled'])} | {f3(r['auc_shuffled'])} | {f3(r['auc_labelnull_real'])} | {r['dauc_vs_uncoupled']:+.3f} | {r['dauc_vs_shuffled']:+.3f} | {fp(r['q_chance'])} | {fp(r['q_vs_uncoupled'])} | {fp(r['q_vs_shuffled'])} | {v} |")
L += ['', 'Zero-fit metrics (grammatical minus ungrammatical, per individual):', '', '| regime | substrate | metric | diff real | diff unc | diff shuf | p one | q one | q vs unc | q vs shuf | g vs unc | hit |', '|' + '---|' * 12]
for r in z1:
    L.append(f"| {r['regime']} | {r['substrate']} | {r['metric']} | {r['diff_real']:+.4f} | {r['diff_uncoupled']:+.4f} | {r['diff_shuffled']:+.4f} | {fp(r['p_one'])} | {fp(r['q_one'])} | {fp(r['q_vs_uncoupled'])} | {fp(r['q_vs_shuffled'])} | {r['g_vs_uncoupled']:+.2f} | {'yes' if r['hit'] else 'no'} |")
t2 = J['test2_readout']; z2 = J['test2_zerofit']
L += ['', '## Test 2: rule density (same intervals, structure levels 3..0)', '',
      f"Readout verdicts: {sum(r['competent'] for r in t2)}/{len(t2)} competent, {sum(r['wiring_specific'] for r in t2)} wiring-specific. Zero-fit hits: {sum(r['hit'] for r in z2)}/{len(z2)}.", '',
      '| regime | substrate | readout | rho real | rho unc | rho shuf | label-null mean | drho vs unc | drho vs shuf | q chance | q vs unc | q vs shuf | verdict |', '|' + '---|' * 13]
for r in t2:
    v = 'wiring-specific' if r['wiring_specific'] else ('competent' if r['competent'] else 'no')
    L.append(f"| {r['regime']} | {r['substrate']} | {r['readout']} | {r['rho_real']:+.3f} | {r['rho_uncoupled']:+.3f} | {r['rho_shuffled']:+.3f} | {r['rho_labelnull_real']:+.3f} | {r['drho_vs_uncoupled']:+.3f} | {r['drho_vs_shuffled']:+.3f} | {fp(r['q_chance'])} | {fp(r['q_vs_uncoupled'])} | {fp(r['q_vs_shuffled'])} | {v} |")
L += ['', 'Zero-fit metrics (slope per structure level, per individual):', '', '| regime | substrate | metric | slope real | slope unc | slope shuf | p one | q one | q vs unc | q vs shuf | g vs unc | hit |', '|' + '---|' * 12]
for r in z2:
    L.append(f"| {r['regime']} | {r['substrate']} | {r['metric']} | {r['slope_real']:+.5f} | {r['slope_uncoupled']:+.5f} | {r['slope_shuffled']:+.5f} | {fp(r['p_one'])} | {fp(r['q_one'])} | {fp(r['q_vs_uncoupled'])} | {fp(r['q_vs_shuffled'])} | {r['g_vs_uncoupled']:+.2f} | {'yes' if r['hit'] else 'no'} |")
t3 = J['test3']; lc = J['test3_vs_random']
L += ['', '## Test 3: lesions (battery-01 behaviours; Plato-form lesions vs random lesions on rewired graphs)', '',
      f"Releases: Plato {sum(bool(r.get('release')) for r in t3 if r['family'] == 'plato')} of {sum(1 for r in t3 if r['family'] == 'plato' and r['behaviour'] != 'transmission')} lesion x behaviour cells; random {sum(bool(r.get('release')) for r in t3 if r['family'] == 'random')} of {sum(1 for r in t3 if r['family'] == 'random' and r['behaviour'] != 'transmission')}.", '',
      '| regime | form | behaviour | mean delta Plato | max delta Plato | mean delta random | max delta random | p | q | releases Plato | releases random |', '|' + '---|' * 11]
for r in lc:
    L.append(f"| {r['regime']} | {r['form']} | {r['behaviour']} | {r['mean_delta_plato']:+.4f} | {r['max_delta_plato']:+.4f} | {r['mean_delta_random']:+.4f} | {r['max_delta_random']:+.4f} | {fp(r['p_two_sided'])} | {fp(r['q'])} | {r['releases_plato']} | {r['releases_random']} |")
rel = [r for r in t3 if r.get('release')]
if rel:
    L += ['', 'Release cells:', '']
    for r in rel: L.append(f"- {r['family']} {r['regime']} {r['form']} {r['lesion']} {r['behaviour']}: delta {r['delta']:+.4f}, dz {r['dz']:.2f}, q {fp(r['q_up'])}, specific {r.get('specific')}")
pl = sorted([r for r in t3 if r['family'] == 'plato' and r['behaviour'] != 'transmission'], key=lambda r: r['p_up'])[:8]
L += ['', 'Smallest p_up among Plato lesions (whatever the verdict):', '']
for r in pl: L.append(f"- {r['regime']} {r['form']} {r['lesion']} {r['behaviour']}: delta {r['delta']:+.4f}, dz {r['dz']:.2f}, p {fp(r['p_up'])}, q {fp(r['q_up'])}, present lesioned {r['present_lesioned']}, present intact {r['present_intact']}")
t5 = J['test5']
L += ['', '## Test 5: multiples (free-running copies, locking partitions)', '',
      f"Multiples (beats combinatorial null): {sum(r['multiples'] for r in t5)}/{len(t5)}; form-specific (also differs from rewired graphs): {sum(r['form_specific'] for r in t5)}.", '',
      '| K | substrate | A_diff real | A_same real | exact match | clusters | nontrivial | A comb null | A rewired mean (sd) | A uncoupled | q comb | q rewired | verdict |', '|' + '---|' * 13]
for r in t5:
    v = 'form-specific' if r['form_specific'] else ('multiples' if r['multiples'] else 'no')
    L.append(f"| {r['K']:g} | {r['substrate']} | {f3(r['A_diff_real'])} | {f3(r['A_same_real'])} | {f3(r['exact_diff_real'])} | {r['mean_clusters_real']:.1f} | {r['frac_nontrivial_real']:.2f} | {f3(r['A_diff_comb_null'])} | {f3(r['A_diff_rewired_mean'])} ({r['A_diff_rewired_sd']:.3f}) | {f3(r['A_diff_uncoupled'])} | {fp(r['q_comb'])} | {fp(r['q_rewired'])} | {v} |")
L += ['', '## Test 4: effort ledger (readout budget next to competence)', '', 'Hand-set constants, tuned parameters (none) and pilot runs: battery/kl_tests/effort_ledger.yaml. Per readout cell:', '',
      '| test | regime | substrate | readout | weights fitted | train rows | refits | sim s (3 kinds) | competence real | delta vs best null | delta vs input positional |', '|' + '---|' * 11]
bp = J['input_baselines']['input_positional']
for r in t1:
    L.append(f"| 1 | {r['regime']} | {r['substrate']} | {r['readout']} | {r['n_features'] + 1} | {r['n_train']} | {1 + 1000} | {r['secs_sim']:.0f} | AUC {f3(r['auc_real'])} | {r['auc_real'] - max(r['auc_uncoupled'], r['auc_shuffled']):+.3f} | {r['auc_real'] - bp:+.3f} |")
for r in t2:
    L.append(f"| 2 | {r['regime']} | {r['substrate']} | {r['readout']} | {r['n_features'] + 1} | {r['n_train']} | {1 + 1000} | {r['secs_sim']:.0f} | rho {r['rho_real']:+.3f} | {r['rho_real'] - max(r['rho_uncoupled'], r['rho_shuffled']):+.3f} | n/a |")
if SC is not None:
    L += ['', '## Simulator check (dt halved; Heun integrator)', '']
    if not SC: L.append('No hits, so nothing to check.')
    for s in SC:
        L.append(f"- {s['test']} {s['kind']} {s['cell']} {s['measure']}: original effect {s['effect_original']:+.4f}; " + '; '.join(f"{k}: criteria {'met' if v['ok'] else 'not met'}, effect {v['effect']:+.4f}" for k, v in s['variants'].items()) + f" -> {'SURVIVED' if s['survived'] else 'did not survive'}")
open(os.path.join(RES, 'kl_tables.md'), 'w').write('\n'.join(L) + '\n')

fig, ax = plt.subplots(2, 2, figsize=(11, 9))
a = ax[0, 0]
for k, c in [('uncoupled', 'tab:gray'), ('shuffled', 'tab:orange')]:
    a.scatter([r[f'auc_{k}'] for r in t1], [r['auc_real'] for r in t1], s=14, c=c, label=f'vs {k}')
a.plot([0.3, 1], [0.3, 1], 'k:', lw=0.8); a.axhline(bp, color='tab:green', lw=0.8, ls='--', label='input positional baseline')
a.set_xlabel('null AUC'); a.set_ylabel('real AUC'); a.set_title('Test 1: grammar AUC, held-out strings + copies'); a.legend(fontsize=7)
a = ax[0, 1]
for k, c in [('uncoupled', 'tab:gray'), ('shuffled', 'tab:orange')]:
    a.scatter([r[f'rho_{k}'] for r in t2], [r['rho_real'] for r in t2], s=14, c=c, label=f'vs {k}')
a.plot([-0.5, 1], [-0.5, 1], 'k:', lw=0.8); a.set_xlabel('null rho'); a.set_ylabel('real rho'); a.set_title('Test 2: structure-level decoding'); a.legend(fontsize=7)
a = ax[1, 0]
B = ['habituation', 'sensitization', 'association', 'anticipation']
for i, b in enumerate(B):
    for fam, c, off in [('plato', 'tab:blue', -0.15), ('random', 'tab:orange', 0.15)]:
        d = np.array([r['dz'] for r in t3 if r['behaviour'] == b and r['family'] == fam])
        a.scatter(np.full(d.size, i + off) + np.random.default_rng(i).normal(0, 0.03, d.size), d, s=5, c=c, alpha=0.5, label=fam if i == 0 else None)
a.axhline(0.5, color='k', lw=0.6, ls=':'); a.set_xticks(range(4)); a.set_xticklabels(B, fontsize=8); a.set_ylabel('dz (lesioned - intact)'); a.set_title('Test 3: lesion effects, Plato vs random lesions'); a.legend(fontsize=7)
a = ax[1, 1]
x = np.arange(len(t5))
a.plot(x, [r['A_diff_real'] for r in t5], 'o', ms=4, label='real'); a.plot(x, [r['A_diff_comb_null'] for r in t5], 'x', ms=4, c='tab:gray', label='combinatorial null')
a.errorbar(x, [r['A_diff_rewired_mean'] for r in t5], yerr=[2 * r['A_diff_rewired_sd'] for r in t5], fmt='s', ms=3, c='tab:orange', label='rewired mean +-2sd')
a.set_xticks(x); a.set_xticklabels([f"{r['substrate']} K{r['K']:g}" for r in t5], rotation=90, fontsize=5); a.set_ylabel('A_diff (mean ARI)'); a.set_title('Test 5: multiples'); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(RES, 'kl_summary.png'), dpi=130)
print('wrote', os.path.join(RES, 'kl_tables.md'))
