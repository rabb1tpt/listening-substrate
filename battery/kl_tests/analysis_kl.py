"""FROZEN analysis for the kl-tests (committed with prereg_kl.md before any test data). Reads battery/raw_kl/, writes
battery/results/kl_tests/kl_results.json and CSVs. Usage: python analysis_kl.py [raw_root] [out_dir]
All hypotheses, metrics, nulls, thresholds and the BH correction are as in prereg_kl.md.
"""
import os, sys, json, itertools, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from analysis import indices, p_one, p_two_sample, hedges, MIN as BAT_MIN, BEHAVIOURS, UNITS   # battery-01 frozen helpers
from stimuli import grammar_set, rule_density_set, input_features
import run_kl
from run_kl import REGIMES, SUBSTRATES, KINDS, MAXLEN, LES_FORMS, MULT_K, MULT_IND, MULT_IC, MULT_REWIRED

LAM = 1.0            # ridge penalty on standardised features (fixed, never tuned)
NPERM_LABEL = 1000   # label permutations for the readout chance null
NPERM_SWAP = 2000    # paired item-level swap permutations, real vs null readout
Q = 0.05
MIN_DAUC = 0.05; MIN_AUC = 0.55; MIN_DRHO = 0.10; MIN_G = 0.5; MIN_DARI = 0.05; LOCK = 0.95

def bh(p):
    p = np.asarray(p, float); n = p.size
    if n == 0: return p
    o = np.argsort(p); q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty(n); out[o] = np.minimum(q, 1.0); return out

def p_one_two_sided(x, rng, nperm=20000):
    m = abs(x.mean()); s = rng.choice([-1.0, 1.0], (nperm, x.size))
    return (1 + np.sum(np.abs((s * x).mean(1)) >= m - 1e-15)) / (nperm + 1)

def auc(score, y):
    r = np.argsort(np.argsort(score, kind='mergesort'), kind='mergesort').astype(float)
    # average ranks for ties
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    n1 = y.sum(); n0 = y.size - n1
    return (r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)

def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])

def ridge_fit(X, Y):
    """X (N,F) standardised with train stats; Y (N,) or (N,P). Returns weights (F+1, ...) with unpenalised intercept."""
    mu = X.mean(0); sd = X.std(0); sd[sd == 0] = 1
    Z = (X - mu) / sd; Z1 = np.hstack([Z, np.ones((Z.shape[0], 1))])
    P = LAM * np.eye(Z1.shape[1]); P[-1, -1] = 0
    H = np.linalg.solve(Z1.T @ Z1 + P, Z1.T)
    return H @ Y, mu, sd

def ridge_score(w, mu, sd, X):
    Z = (X - mu) / sd; return np.hstack([Z, np.ones((Z.shape[0], 1))]) @ w

def feats(d, which):
    z = d[which + '_z']; v = d[which + '_v']
    return np.hstack([z.real, z.imag, v / 10.0])

def readout_test(Xtr, ytr_item, item_tr, Xte, yte, item_te, rng, stat):
    """Fit on train rows, score test rows. Label null: permute labels across train items (whole items)."""
    w, mu, sd = ridge_fit(Xtr, ytr_item[item_tr].astype(float))
    s = ridge_score(w, mu, sd, Xte); obs = stat(s, yte)
    uniq = np.unique(item_tr); Yp = np.empty((Xtr.shape[0], NPERM_LABEL))
    for k in range(NPERM_LABEL):
        lab = ytr_item.copy(); lab[uniq] = rng.permutation(ytr_item[uniq]); Yp[:, k] = lab[item_tr]
    wp, _, _ = ridge_fit(Xtr, Yp); sp = ridge_score(wp, mu, sd, Xte)
    null = np.array([stat(sp[:, k], yte) for k in range(NPERM_LABEL)])
    p = (1 + np.sum(null >= obs)) / (NPERM_LABEL + 1)
    return s, obs, p, float(null.mean())

def swap_test(sa, sb, y, item, rng, stat):
    """Paired test that model a's test statistic exceeds model b's: per test item, swap the two models' standardised scores."""
    za = (sa - sa.mean()) / (sa.std() + 1e-12); zb = (sb - sb.mean()) / (sb.std() + 1e-12)
    obs = stat(za, y) - stat(zb, y); items = np.unique(item); cnt = 0
    pos = np.searchsorted(items, item)
    for _ in range(NPERM_SWAP):
        flip = rng.random(items.size) < 0.5; f = flip[pos]
        a = np.where(f, zb, za); b = np.where(f, za, zb)
        cnt += (stat(a, y) - stat(b, y)) >= obs - 1e-12
    return float(obs), (1 + cnt) / (NPERM_SWAP + 1)

def load(path):
    d = np.load(path); return {k: d[k] for k in d.files}

# ---------------- test 1 ----------------
def test1(raw, rng, regs=None, subs=None):
    items = grammar_set(3, MAXLEN); y_item = np.array([it['label'] for it in items]); part = np.array([it['part'] for it in items])
    seqs = [it['seq'] for it in items]
    P, B = input_features(seqs, MAXLEN)
    tr_i = np.where(part == 'train')[0]; te_i = np.where(part == 'test')[0]
    base = {}
    for name, X in [('input_positional', P), ('input_bigram', B)]:
        w, mu, sd = ridge_fit(X[tr_i], y_item[tr_i].astype(float)); base[name] = float(auc(ridge_score(w, mu, sd, X[te_i]), y_item[te_i]))
    rows, zrows = [], []
    for reg, sub in itertools.product(regs or REGIMES, subs or SUBSTRATES):
        fs = {k: os.path.join(raw, f'{reg}__{sub}__{k}.npz') for k in KINDS}
        if not all(os.path.exists(f) for f in fs.values()): continue
        D = {k: load(f) for k, f in fs.items()}
        ind, item = D['real']['ind'], D['real']['item']
        tr = (part[item] == 'train') & (ind < N_HALF); te = (part[item] == 'test') & (ind >= N_HALF)
        yte = y_item[item[te]]
        for ro in ('end', 'integ'):
            S = {}; R = dict(regime=reg, substrate=sub, readout=ro, n_features=int(feats(D['real'], ro).shape[1]), n_train=int(tr.sum()), n_test=int(te.sum()))
            for k in KINDS:
                X = feats(D[k], ro)
                S[k], R[f'auc_{k}'], R[f'p_chance_{k}'], R[f'auc_labelnull_{k}'] = readout_test(X[tr], y_item, item[tr], X[te], yte, item[te], rng, auc)
            for k in ('uncoupled', 'shuffled'):
                R[f'dauc_vs_{k}'], R[f'p_vs_{k}'] = swap_test(S['real'], S[k], yte, item[te], rng, auc)
            R['secs_sim'] = float(sum(D[k]['secs'] for k in KINDS))
            rows.append(R)
        for met in ('plv_resp', 'R_seq', 'R_end'):
            dd = {}
            for k in KINDS:
                x = D[k][met]; lab = y_item[D[k]['item']]
                dd[k] = np.array([x[(D[k]['ind'] == i) & (lab == 1)].mean() - x[(D[k]['ind'] == i) & (lab == 0)].mean() for i in range(run_kl.N_IND)])
            zrows.append(dict(regime=reg, substrate=sub, metric=met, diff_real=float(dd['real'].mean()), diff_uncoupled=float(dd['uncoupled'].mean()),
                              diff_shuffled=float(dd['shuffled'].mean()), p_one=p_one_two_sided(dd['real'], rng),
                              p_vs_uncoupled=p_two_sample(dd['real'], dd['uncoupled'], rng, two_sided=True),
                              p_vs_shuffled=p_two_sample(dd['real'], dd['shuffled'], rng, two_sided=True),
                              g_vs_uncoupled=float(hedges(dd['real'], dd['uncoupled'])), g_vs_shuffled=float(hedges(dd['real'], dd['shuffled']))))
    return rows, zrows, base

N_HALF = 8   # individuals 0-7 train the readout, 8-15 test it

# ---------------- test 2 ----------------
def test2(raw, rng, regs=None, subs=None):
    items = rule_density_set(); lvl_item = np.array([it['level'] for it in items]); part = np.array([it['part'] for it in items])
    rows, zrows = [], []
    for reg, sub in itertools.product(regs or REGIMES, subs or SUBSTRATES):
        fs = {k: os.path.join(raw, f'{reg}__{sub}__{k}.npz') for k in KINDS}
        if not all(os.path.exists(f) for f in fs.values()): continue
        D = {k: load(f) for k, f in fs.items()}
        ind, item = D['real']['ind'], D['real']['item']
        tr = (part[item] == 'train') & (ind < N_HALF); te = (part[item] == 'test') & (ind >= N_HALF)
        yte = lvl_item[item[te]]
        stat = lambda s, y: spearman(s, y)
        for ro in ('end', 'integ'):
            S = {}; R = dict(regime=reg, substrate=sub, readout=ro, n_features=int(feats(D['real'], ro).shape[1]), n_train=int(tr.sum()), n_test=int(te.sum()))
            for k in KINDS:
                X = feats(D[k], ro)
                S[k], R[f'rho_{k}'], R[f'p_chance_{k}'], R[f'rho_labelnull_{k}'] = readout_test(X[tr], lvl_item, item[tr], X[te], yte, item[te], rng, stat)
            for k in ('uncoupled', 'shuffled'):
                R[f'drho_vs_{k}'], R[f'p_vs_{k}'] = swap_test(S['real'], S[k], yte, item[te], rng, stat)
            R['secs_sim'] = float(sum(D[k]['secs'] for k in KINDS))
            rows.append(R)
        for met in ('plv_resp', 'R_seq', 'R_end'):
            sl = {}
            for k in KINDS:
                x = D[k][met]; lv = lvl_item[D[k]['item']]; out = []
                for i in range(run_kl.N_IND):
                    m = D[k]['ind'] == i
                    means = np.array([x[m & (lv == l)].mean() for l in range(4)])
                    out.append(np.polyfit(np.arange(4.0), means, 1)[0])      # slope per structure level (level means, OLS)
                sl[k] = np.array(out)
            zrows.append(dict(regime=reg, substrate=sub, metric=met, slope_real=float(sl['real'].mean()), slope_uncoupled=float(sl['uncoupled'].mean()),
                              slope_shuffled=float(sl['shuffled'].mean()), p_one=p_one_two_sided(sl['real'], rng),
                              p_vs_uncoupled=p_two_sample(sl['real'], sl['uncoupled'], rng, two_sided=True),
                              p_vs_shuffled=p_two_sample(sl['real'], sl['shuffled'], rng, two_sided=True),
                              g_vs_uncoupled=float(hedges(sl['real'], sl['uncoupled'])), g_vs_shuffled=float(hedges(sl['real'], sl['shuffled']))))
    return rows, zrows

# ---------------- test 3 ----------------
def present_rule(x_idx, u_idx, b, rng):
    x = x_idx[b]; responds = x_idx['transmission'].mean() >= BAT_MIN['plv']
    ok = bool(responds and x.mean() >= BAT_MIN[UNITS[b]] and p_one(x, rng) < 0.05 and p_two_sample(x, u_idx[b], rng) < 0.05 and hedges(x, u_idx[b]) >= MIN_G)
    if b == 'habituation': ok = ok and p_one(x_idx['recovery'], rng) < 0.05
    if b == 'association': ok = ok and p_one(x_idx['assoc_vs_alone_0.5'], rng) < 0.05
    return ok

def test3(raw, rng, regs=None, forms=None):
    rows = []
    for reg in regs or REGIMES:
        for form in forms or LES_FORMS:
            keys = [k for k, _ in run_kl.lesion_variants(form)[0]]
            f = lambda k: os.path.join(raw, f'{reg}__{form}__{k}.npz')
            if not os.path.exists(f('uncoupled')): continue
            I = {k: indices(load(f(k))) for k in keys if os.path.exists(f(k))}
            U = I['uncoupled']
            for k in keys:
                if k in ('intact', 'uncoupled') or k.endswith('-intact') or k not in I: continue
                ref = 'intact' if not k.startswith('rw') else k.split('-')[0] + '-intact'
                if ref not in I: continue
                for b in BEHAVIOURS + ['transmission']:
                    dlt = I[k][b] - I[ref][b]
                    sd = dlt.std(ddof=1)
                    r = dict(regime=reg, form=form, lesion=k, family='plato' if ref == 'intact' else 'random', behaviour=b,
                             effect_lesioned=float(I[k][b].mean()), effect_intact=float(I[ref][b].mean()), delta=float(dlt.mean()),
                             dz=float(dlt.mean() / sd) if sd > 0 else 0.0, p_up=p_one(dlt, rng) if sd > 0 else 1.0)
                    if b != 'transmission':
                        r['present_lesioned'] = present_rule(I[k], U, b, rng); r['present_intact'] = present_rule(I[ref], U, b, rng)
                    rows.append(r)
    return rows

# ---------------- test 5 ----------------
def partition(plv):
    n = plv.shape[0]; par = list(range(n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(n):
        for j in range(i + 1, n):
            if plv[i, j] >= LOCK: par[find(i)] = find(j)
    roots = [find(i) for i in range(n)]; _, lab = np.unique(roots, return_inverse=True); return lab

def ari(a, b):
    if np.array_equal(a, b): return 1.0
    n = a.size; ct = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(ct, (a, b), 1)
    c2 = lambda x: x * (x - 1) / 2
    sij = c2(ct).sum(); sa = c2(ct.sum(1)).sum(); sb = c2(ct.sum(0)).sum(); tot = c2(n)
    exp = sa * sb / tot; mx = (sa + sb) / 2
    return float((sij - exp) / (mx - exp)) if mx != exp else 0.0

def canon(lab):
    _, first = np.unique(lab, return_index=True); order = np.argsort(first); m = np.empty_like(order); m[order] = np.arange(order.size); return m[lab]

def agreement(labs, same_ind):
    """labs: list of partitions for copies c = ind*MULT_IC + ic. Mean ARI over pairs with different individuals (diff) or same individual (same)."""
    C = len(labs); a_d, a_s, e_d = [], [], []
    for i in range(C):
        for j in range(i + 1, C):
            v = ari(labs[i], labs[j]); same = (i // MULT_IC) == (j // MULT_IC)
            (a_s if same else a_d).append(v)
            if not same: e_d.append(np.array_equal(canon(labs[i]), canon(labs[j])))
    return float(np.mean(a_d)), float(np.mean(a_s)), float(np.mean(e_d))

def nontrivial(lab):
    k = lab.max() + 1; return 1 < k < lab.size

def test5(raw, rng, Ks=None, subs=None, nperm=1000):
    rows = []
    C = MULT_IND * MULT_IC
    for K, sub in itertools.product(Ks or MULT_K, subs or SUBSTRATES):
        fs = {k: os.path.join(raw, f'K{int(K)}__{sub}__{k}.npz') for k in KINDS}
        if not all(os.path.exists(f) for f in fs.values()): continue
        L = {k: [partition(p) for p in load(f)['plv']] for k, f in fs.items()}
        A = {}
        for k in ('real', 'uncoupled'):
            A[k] = agreement(L[k], None)
        rw = [agreement(L['shuffled'][r * C:(r + 1) * C], None)[0] for r in range(MULT_REWIRED)]
        real = L['real']; obs = A['real'][0]
        null = []
        for _ in range(nperm):
            permd = [lab[rng.permutation(lab.size)] for lab in real]
            null.append(agreement(permd, None)[0])
        null = np.array(null); rw = np.array(rw); mr = rw.mean()
        rows.append(dict(K=K, substrate=sub, A_diff_real=obs, A_same_real=A['real'][1], exact_diff_real=A['real'][2],
                         mean_clusters_real=float(np.mean([l.max() + 1 for l in real])), frac_nontrivial_real=float(np.mean([nontrivial(l) for l in real])),
                         A_diff_uncoupled=A['uncoupled'][0], A_diff_comb_null=float(null.mean()), p_comb=(1 + np.sum(null >= obs - 1e-12)) / (nperm + 1),
                         A_diff_rewired_mean=float(mr), A_diff_rewired_sd=float(rw.std()), p_rewired=(1 + np.sum(np.abs(rw - mr) >= abs(obs - mr) - 1e-12)) / (MULT_REWIRED + 1),
                         frac_nontrivial_rewired=float(np.mean([nontrivial(l) for l in L['shuffled']]))))
    return rows

# ---------------- verdicts + BH ----------------
def verdicts(t1, z1, t2, z2, t3, t5):
    fam = {}
    P1 = [r[f'p_chance_real'] for r in t1] + [r['p_vs_uncoupled'] for r in t1] + [r['p_vs_shuffled'] for r in t1]
    P1z = [r[k] for r in z1 for k in ('p_one', 'p_vs_uncoupled', 'p_vs_shuffled')]
    q = bh(P1 + P1z); n = len(t1)
    for i, r in enumerate(t1):
        r['q_chance'], r['q_vs_uncoupled'], r['q_vs_shuffled'] = q[i], q[n + i], q[2 * n + i]
        r['competent'] = bool(r['auc_real'] >= MIN_AUC and r['q_chance'] < Q and r['q_vs_uncoupled'] < Q and r['dauc_vs_uncoupled'] >= MIN_DAUC)
        r['wiring_specific'] = bool(r['competent'] and r['q_vs_shuffled'] < Q and r['dauc_vs_shuffled'] >= MIN_DAUC)
    for i, r in enumerate(z1):
        r['q_one'], r['q_vs_uncoupled'], r['q_vs_shuffled'] = q[3 * n + 3 * i: 3 * n + 3 * i + 3]
        r['hit'] = bool(r['q_one'] < Q and r['q_vs_uncoupled'] < Q and abs(r['g_vs_uncoupled']) >= MIN_G)
        r['wiring_specific'] = bool(r['hit'] and r['q_vs_shuffled'] < Q and abs(r['g_vs_shuffled']) >= MIN_G)
    fam['test1'] = len(q)
    P2 = [r['p_chance_real'] for r in t2] + [r['p_vs_uncoupled'] for r in t2] + [r['p_vs_shuffled'] for r in t2]
    P2z = [r[k] for r in z2 for k in ('p_one', 'p_vs_uncoupled', 'p_vs_shuffled')]
    q = bh(P2 + P2z); n = len(t2)
    for i, r in enumerate(t2):
        r['q_chance'], r['q_vs_uncoupled'], r['q_vs_shuffled'] = q[i], q[n + i], q[2 * n + i]
        r['competent'] = bool(r['rho_real'] >= MIN_DRHO and r['q_chance'] < Q and r['q_vs_uncoupled'] < Q and r['drho_vs_uncoupled'] >= MIN_DRHO)
        r['wiring_specific'] = bool(r['competent'] and r['q_vs_shuffled'] < Q and r['drho_vs_shuffled'] >= MIN_DRHO)
    for i, r in enumerate(z2):
        r['q_one'], r['q_vs_uncoupled'], r['q_vs_shuffled'] = q[3 * n + 3 * i: 3 * n + 3 * i + 3]
        r['hit'] = bool(r['q_one'] < Q and r['q_vs_uncoupled'] < Q and abs(r['g_vs_uncoupled']) >= MIN_G)
        r['wiring_specific'] = bool(r['hit'] and r['q_vs_shuffled'] < Q and abs(r['g_vs_shuffled']) >= MIN_G)
    fam['test2'] = len(q)
    for famname in ('plato', 'random'):
        rr = [r for r in t3 if r['family'] == famname and r['behaviour'] != 'transmission']
        q = bh([r['p_up'] for r in rr])
        for r, qq in zip(rr, q):
            r['q_up'] = qq
            r['release'] = bool(qq < Q and r['delta'] >= BAT_MIN[UNITS[r['behaviour']]] and r['dz'] >= MIN_G and r['present_lesioned'] and not r['present_intact'])
        fam['test3_' + famname] = len(q)
    rel = {}
    for r in t3:
        if r.get('release'): rel.setdefault((r['regime'], r['form'], r['lesion']), []).append(r['behaviour'])
    for r in t3:
        if r.get('release'): r['specific'] = len(rel[(r['regime'], r['form'], r['lesion'])]) == 1
    q = bh([r['p_comb'] for r in t5] + [r['p_rewired'] for r in t5]); n = len(t5)
    for i, r in enumerate(t5):
        r['q_comb'], r['q_rewired'] = q[i], q[n + i]
        r['multiples'] = bool(r['q_comb'] < Q and r['A_diff_real'] - r['A_diff_comb_null'] >= MIN_DARI and r['frac_nontrivial_real'] >= 0.25)
        r['form_specific'] = bool(r['multiples'] and r['q_rewired'] < Q and abs(r['A_diff_real'] - r['A_diff_rewired_mean']) >= MIN_DARI)
    fam['test5'] = len(q)
    return fam

def lesion_compare(t3, rng):
    """Random-lesion null comparison: Plato-form lesion deltas vs rewired-graph lesion deltas (two-sided, difference of means)."""
    out = []
    for reg, form, b in itertools.product(REGIMES, LES_FORMS, BEHAVIOURS + ['transmission']):
        x = np.array([r['delta'] for r in t3 if (r['regime'], r['form'], r['behaviour'], r['family']) == (reg, form, b, 'plato')])
        y = np.array([r['delta'] for r in t3 if (r['regime'], r['form'], r['behaviour'], r['family']) == (reg, form, b, 'random')])
        if x.size == 0 or y.size == 0: continue
        nrel_p = sum(1 for r in t3 if (r['regime'], r['form'], r['behaviour'], r['family']) == (reg, form, b, 'plato') and r.get('release'))
        nrel_r = sum(1 for r in t3 if (r['regime'], r['form'], r['behaviour'], r['family']) == (reg, form, b, 'random') and r.get('release'))
        out.append(dict(regime=reg, form=form, behaviour=b, mean_delta_plato=float(x.mean()), max_delta_plato=float(x.max()), mean_delta_random=float(y.mean()),
                        max_delta_random=float(y.max()), p_two_sided=p_two_sample(x, y, rng, two_sided=True), n_plato=int(x.size), n_random=int(y.size),
                        releases_plato=nrel_p, releases_random=nrel_r))
    q = bh([r['p_two_sided'] for r in out])
    for r, qq in zip(out, q): r['q'] = qq
    return out

def main():
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'raw_kl')
    res = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'results', 'kl_tests'); os.makedirs(res, exist_ok=True)
    rng = np.random.default_rng(20261215)
    t1, z1, base = test1(os.path.join(raw, 'grammar'), rng)
    t2, z2 = test2(os.path.join(raw, 'density'), rng)
    t3 = test3(os.path.join(raw, 'lesion'), rng)
    t5 = test5(os.path.join(raw, 'multiples'), rng)
    fam = verdicts(t1, z1, t2, z2, t3, t5)
    lc = lesion_compare(t3, rng)
    allp = ([r[k] for r in t1 for k in ('p_chance_real', 'p_vs_uncoupled', 'p_vs_shuffled')] + [r[k] for r in z1 + z2 for k in ('p_one', 'p_vs_uncoupled', 'p_vs_shuffled')]
            + [r[k] for r in t2 for k in ('p_chance_real', 'p_vs_uncoupled', 'p_vs_shuffled')] + [r['p_up'] for r in t3 if r['family'] == 'plato' and r['behaviour'] != 'transmission']
            + [r[k] for r in t5 for k in ('p_comb', 'p_rewired')])
    J = dict(families=fam, global_min_q=float(bh(allp).min()) if allp else None, n_primary_p=len(allp), input_baselines=base,
             test1_readout=t1, test1_zerofit=z1, test2_readout=t2, test2_zerofit=z2, test3=t3, test3_vs_random=lc, test5=t5)
    json.dump(J, open(os.path.join(res, 'kl_results.json'), 'w'), indent=1, default=float)
    print('families', fam, 'global min q', J['global_min_q'])
    print('test1 competent', sum(r['competent'] for r in t1), '/', len(t1), 'zero-fit hits', sum(r['hit'] for r in z1), '/', len(z1))
    print('test2 competent', sum(r['competent'] for r in t2), '/', len(t2), 'zero-fit hits', sum(r['hit'] for r in z2), '/', len(z2))
    print('test3 releases plato', sum(bool(r.get('release')) for r in t3 if r['family'] == 'plato'), 'random', sum(bool(r.get('release')) for r in t3 if r['family'] == 'random'))
    print('test5 multiples', sum(r['multiples'] for r in t5), 'form-specific', sum(r['form_specific'] for r in t5), '/', len(t5))

if __name__ == '__main__':
    main()
