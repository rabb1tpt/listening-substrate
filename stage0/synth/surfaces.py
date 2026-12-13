"""Step 1 of the rehearsal: run the phase-model boards and get accuracy as a function of
temperature and supply voltage, for a 'hardware' parameter draw and for its 'simulation'
(a fitted, slightly wrong copy). Output: results/surfaces.json.

Each board's readout is trained once at 25 C and nominal supply, then frozen and hashed.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from sim.graphs import BOARDS, weight_matrix
from sim.oscillators import Params, run, targets
from sim import readout

TGRID = np.array([19., 22., 25., 28., 31.])
DVGRID = np.array([-0.6, -0.3, 0.0, 0.3, 0.6])   # supply offset from nominal, V
VNOM = 5.0
N_CAL, N_EVAL = 4000, 3000

def quad_fit(T, dV, acc):
    X = np.c_[np.ones_like(T), T - 25, dV, (T - 25)**2, dV**2, (T - 25) * dV]
    beta, *_ = np.linalg.lstsq(X, acc, rcond=None)
    return beta.tolist()

def one(board, seed=11):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    W, nodes = weight_matrix(BOARDS[board]()); n = W.shape[0]
    hw = Params(n, np.random.default_rng(seed + 1), eps_sd=0.005, K=20.0)
    sim = hw.perturbed(np.random.default_rng(seed + 2))
    bits = rng.integers(0, 2, N_CAL); y = targets(bits)
    f = run(W, [hw], bits, [25.0], [VNOM], VNOM, rng)[0]
    ro = readout.fit(f[2:], y[2:])
    Tg, Vg = np.meshgrid(TGRID, DVGRID, indexing='ij'); Tg, Vg = Tg.ravel(), Vg.ravel()
    plist = [hw] * len(Tg) + [sim] * len(Tg)
    bits = rng.integers(0, 2, N_EVAL); y = targets(bits)
    F = run(W, plist, bits, np.r_[Tg, Tg], VNOM + np.r_[Vg, Vg], VNOM, rng)
    acc = np.array([readout.accuracy(F[i, 2:], y[2:], ro) for i in range(len(plist))])
    a_hw, a_sim = acc[:len(Tg)], acc[len(Tg):]
    return board, {'n_cells': n, 'readout_sha256': readout.digest(ro), 'grid_T': Tg.tolist(), 'grid_dV': Vg.tolist(),
                   'acc_hw': a_hw.tolist(), 'acc_sim': a_sim.tolist(),
                   'beta_hw': quad_fit(Tg, Vg, a_hw), 'beta_sim': quad_fit(Tg, Vg, a_sim),
                   'eval_trials': N_EVAL, 'seconds': round(time.time() - t0, 1)}

if __name__ == '__main__':
    out = os.path.join(os.path.dirname(__file__), '..', 'results', 'surfaces.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with Pool(4) as pool:
        res = dict(pool.map(one, list(BOARDS)))
    json.dump(res, open(out, 'w'), indent=1)
    for b, r in res.items():
        print(b, 'acc_hw@25C', round(np.mean([a for a, T, v in zip(r['acc_hw'], r['grid_T'], r['grid_dV']) if T == 25 and v == 0]), 3),
              'mean hw', round(np.mean(r['acc_hw']), 3), 'mean sim', round(np.mean(r['acc_sim']), 3),
              'slopeT hw/sim', round(r['beta_hw'][1], 4), round(r['beta_sim'][1], 4),
              'slopeV hw/sim', round(r['beta_hw'][2], 4), round(r['beta_sim'][2], 4), r['seconds'], 's')
