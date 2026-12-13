"""FROZEN Stage 0 analysis (cards stage0-01 / stage0-02). Written and committed before any data.

Input CSV columns: block, pair, code (X or Y), temp_c, vbat, t_days, acc_obs, acc_sim.
  residual = acc_obs - acc_sim   (hardware minus its own simulation, the Page's gap)

plain    : card stage0-01 as written on the Page (v0.5). Per neighbouring pair,
           D = residual(X) - residual(Y); two-sided t-test, alpha 0.025, AND |mean D| >= 0.02.
adjusted : proposed for the next card version. OLS of residual on [1, X, temp, vbat, time];
           two-sided t-test on the X coefficient, alpha 0.025, AND |coef| >= 0.02.

Labels stay coded (X/Y) here; schedule/blinding.py reveals which is open after this has run.
Usage: python -m analysis.analysis data_coded.csv results.json
"""
import csv, json, sys
import numpy as np
from scipy import stats

ALPHA = 0.025
MARGIN = 0.02

def paired_test(resid, is_x, pair):
    resid = np.asarray(resid, float); is_x = np.asarray(is_x, bool); pair = np.asarray(pair)
    order = np.lexsort((~is_x, pair))
    r, x, p = resid[order], is_x[order], pair[order]
    ok = (p[0::2] == p[1::2]) & x[0::2] & ~x[1::2]
    d = (r[0::2] - r[1::2])[ok]
    n = d.size; m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    tval = m / se; pval = 2 * stats.t.sf(abs(tval), n - 1)
    return {'X_minus_Y': float(m), 'se': float(se), 'p': float(pval), 'n_pairs': int(n),
            'significant': bool(pval < ALPHA), 'flag': bool(pval < ALPHA and abs(m) >= MARGIN)}

def adjusted_test(resid, is_x, temp, vbat, t_days):
    y = np.asarray(resid, float)
    def c(v): v = np.asarray(v, float); return v - v.mean()
    X = np.c_[np.ones_like(y), np.asarray(is_x, float), c(temp), c(vbat), c(t_days)]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta; dof = len(y) - X.shape[1]
    s2 = res @ res / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    b = beta[1]; se = np.sqrt(cov[1, 1]); tval = b / se; pval = 2 * stats.t.sf(abs(tval), dof)
    return {'X_minus_Y': float(b), 'se': float(se), 'p': float(pval), 'n_blocks': int(len(y)),
            'temp_coef': float(beta[2]), 'vbat_coef': float(beta[3]),
            'significant': bool(pval < ALPHA), 'flag': bool(pval < ALPHA and abs(b) >= MARGIN)}

def analyse(rows):
    resid = np.array([float(r['acc_obs']) - float(r['acc_sim']) for r in rows])
    is_x = np.array([r['code'] == 'X' for r in rows])
    pair = np.array([int(r['pair']) for r in rows])
    temp = np.array([float(r['temp_c']) for r in rows]); vbat = np.array([float(r['vbat']) for r in rows])
    t = np.array([float(r['t_days']) for r in rows])
    return {'plain': paired_test(resid, is_x, pair), 'adjusted': adjusted_test(resid, is_x, temp, vbat, t),
            'alpha': ALPHA, 'margin': MARGIN}

def main(argv=None):
    argv = argv or sys.argv[1:]
    with open(argv[0]) as f: rows = list(csv.DictReader(f))
    res = analyse(rows)
    with open(argv[1], 'w') as f: json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    main()
