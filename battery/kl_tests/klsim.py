"""Simulators for the kl-tests. Same reduced phase model as bsim.py (stage0 phase model of 74HC14 RC oscillators,
rotating frame at f0 = 1500 Hz, sine coupling, additive phase noise), generalised in three ways:
  * dt and integrator are parameters (method 'euler' = bsim's Euler-Maruyama; 'heun' = stochastic Heun), for the
    pre-registered simulator check on any hit (halve dt, swap integrator);
  * simulate_seq: each trial gets its own symbol sequence (tones at per-symbol detunings injected at one cell);
  * simulate_free: free-running copies (no drive) for the multiples test.
simulate_battery(..., dt=0.001, method='euler') reproduces bsim.simulate bit for bit (checked in check_klsim.py).
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from bsim import F0, AMP, DET, REGIMES, SUBSTRATES, substrate_graph, io_cells, shuffled   # noqa: E402
from sim.graphs import weight_matrix                                                       # noqa: E402

BASE_DT = 0.001

def cpl(th, W):
    s, c = np.sin(th), np.cos(th)
    return c * (W @ s[..., None])[..., 0] - s * (W @ c[..., None])[..., 0]

def upsample(x, f, axis):
    return x if f == 1 else np.repeat(x, f, axis=axis)

def simulate_battery(W, s1, s2, resp, proto, K, sigma, seed, dt=BASE_DT, method='euler', n_ind=32, n_trial=4):
    """bsim.simulate with dt and integrator as parameters. proto is built at 1 ms and upsampled for smaller dt."""
    f = int(round(BASE_DT / dt)); assert abs(f * dt - BASE_DT) < 1e-12
    amp = upsample(proto['amp'], f, 1); win = upsample(proto['win'], f, 1); nwin = proto['nwin']
    C, T, _ = amp.shape
    M, n, _ = W.shape
    rng = np.random.default_rng(seed)
    eps = np.repeat(rng.normal(0, 0.005, (n_ind, n)), n_trial, axis=0)
    dw = 2 * math.pi * F0 * eps
    th = np.broadcast_to(rng.uniform(0, 2 * math.pi, (M, n)), (C, M, n)).copy()
    phi0 = rng.uniform(0, 2 * math.pi, (M, 2))
    cells = [s1, s2]; resp = np.array(resp)
    acc = np.zeros((C, M, nwin, len(resp), 2), complex)
    vel = np.zeros((C, M, nwin)); cnt = np.zeros((C, nwin))
    sq = sigma * math.sqrt(dt)
    active_amp = amp.any(axis=(0, 2)); active_win = (win >= 0).any(axis=0)
    CH = 2000

    def drift(th_, t_):
        d = dw + K * cpl(th_, W)
        if active_amp[t_]:
            phi = DET[None, :] * (t_ * dt) + phi0
            for ch in (0, 1):
                a = amp[:, t_, ch]
                if a.any():
                    d[:, :, cells[ch]] += a[:, None] * np.sin(phi[None, :, ch] - th_[:, :, cells[ch]])
        return d

    for t in range(T):
        if t % CH == 0:
            xi = rng.standard_normal((min(CH, T - t), M, n))
        d = drift(th, t)
        noise = sq * xi[t % CH][None]
        if method == 'euler':
            step = d * dt + noise
        else:   # stochastic Heun: predictor with the same noise increment, drive held at index t (piecewise-constant stimulus)
            thp = th + d * dt + noise
            d2 = dw + K * cpl(thp, W)
            if active_amp[t]:
                phi = DET[None, :] * ((t + 1) * dt) + phi0
                for ch in (0, 1):
                    a = amp[:, t, ch]
                    if a.any():
                        d2[:, :, cells[ch]] += a[:, None] * np.sin(phi[None, :, ch] - thp[:, :, cells[ch]])
            step = 0.5 * (d + d2) * dt + noise
        if active_win[t]:
            phi = DET[None, :] * (t * dt) + phi0
            for ci in range(C):
                w = win[ci, t]
                if w >= 0:
                    rel = th[ci][:, resp][:, :, None] - phi[:, None, :]
                    acc[ci, :, w] += np.exp(1j * rel)
                    vel[ci, :, w] += (step[ci][:, resp] / dt - dw[:, resp]).mean(-1)
                    cnt[ci, w] += 1
        th += step
    plv = np.abs(acc / np.maximum(cnt, 1)[:, None, :, None, None]).mean(3)
    v = vel / np.maximum(cnt, 1)[:, None, :]
    plv = plv.reshape(C, n_ind, n_trial, nwin, 2).mean(2)
    v = v.reshape(C, n_ind, n_trial, nwin).mean(2)
    return plv, v

def _chunk(M, n):
    return int(max(1, min(2000, 1.5e7 // (M * n))))

def simulate_seq(W, in_cell, resp, sym, seq_mask, end_win, det, amp, K, sigma, eps, seed, dt=BASE_DT, method='euler'):
    """Per-trial symbol sequences. W (n,n) shared or (M,n,n) per trial. sym (M,T) int8 at 1 ms: symbol index or -1.
    seq_mask (M,T) bool: the trial's sequence period (for INTEG features). end_win (t0, t1) in 1 ms steps, common to all trials.
    det (S,) rad/s detuning per symbol; amp rad/s; eps (M,n) frequency errors.
    Returns dict of features (see prereg_kl.md):
      integ_z (M,n) complex: time mean over the sequence of exp(i(theta_j - psi)), psi = phase of the network order parameter
      integ_v (M,n): time mean over the sequence of (phase velocity - own detuning), rad/s
      end_z, end_v: the same over the end window (after the last symbol, no drive)
      plv_resp (M,): |time mean, while a tone is on, of exp(i(theta_r - phi_active))| averaged over response cells
      R_seq (M,), R_end (M,): mean Kuramoto order parameter over the sequence / end window."""
    f = int(round(BASE_DT / dt))
    M, n = eps.shape; T = sym.shape[1] * f
    rng = np.random.default_rng(seed)
    dw = 2 * math.pi * F0 * eps
    th = rng.uniform(0, 2 * math.pi, (M, n))
    S = len(det); phi0 = rng.uniform(0, 2 * math.pi, (M, S))
    resp = np.array(resp); ar = np.arange(M)
    Wb = W if W.ndim == 3 else None
    def coup(x):
        if Wb is None:
            s, c = np.sin(x), np.cos(x); return c * (s @ W.T) - s * (c @ W.T)
        return cpl(x, Wb)
    acc = {k: np.zeros((M, n), complex) for k in ('integ_z', 'end_z')}
    accv = {k: np.zeros((M, n)) for k in ('integ_v', 'end_v')}
    cs = np.zeros(M); ce = 0; ct = np.zeros(M)
    pr = np.zeros((M, len(resp)), complex); Rs = np.zeros(M); Re = np.zeros(M)
    sq = sigma * math.sqrt(dt); CH = _chunk(M, n)
    e0, e1 = end_win[0] * f, end_win[1] * f
    for t in range(T):
        tb = t // f
        if t % CH == 0:
            xi = rng.standard_normal((min(CH, T - t), M, n))
        k = sym[:, tb].astype(np.int64); on = k >= 0; kk = np.where(on, k, 0)
        def drift(x, tt):
            d = dw + K * coup(x)
            if on.any():
                ph = det[kk] * (tt * dt) + phi0[ar, kk]
                d[:, in_cell] += np.where(on, amp * np.sin(ph - x[:, in_cell]), 0.0)
            return d
        d = drift(th, t); noise = sq * xi[t % CH]
        if method == 'euler': step = d * dt + noise
        else:
            thp = th + d * dt + noise
            step = 0.5 * (d + drift(thp, t + 1)) * dt + noise
        z = np.exp(1j * th); op = z.mean(1); R = np.abs(op); u = np.conj(op / np.maximum(R, 1e-12))
        zr = z * u[:, None]; v = step / dt - dw
        m = seq_mask[:, tb]
        if m.any():
            acc['integ_z'] += zr * m[:, None]; accv['integ_v'] += v * m[:, None]; cs += m; Rs += R * m
        if e0 <= t < e1:
            acc['end_z'] += zr; accv['end_v'] += v; ce += 1; Re += R
        if on.any():
            ph = det[kk] * (t * dt) + phi0[ar, kk]
            pr += np.exp(1j * (th[:, resp] - ph[:, None])) * on[:, None]; ct += on
        th += step
    out = dict(integ_z=acc['integ_z'] / np.maximum(cs, 1)[:, None], integ_v=accv['integ_v'] / np.maximum(cs, 1)[:, None],
               end_z=acc['end_z'] / max(ce, 1), end_v=accv['end_v'] / max(ce, 1),
               plv_resp=np.abs(pr / np.maximum(ct, 1)[:, None]).mean(1), R_seq=Rs / np.maximum(cs, 1), R_end=Re / max(ce, 1))
    return out

def simulate_free(W, eps, K, sigma, seed, t_settle=10.0, t_meas=5.0, sub=5, dt=BASE_DT, method='euler'):
    """Free-running copies, no drive. W (n,n) or (M,n,n); eps (M,n). After t_settle, every sub ms (sub steps at 1 ms),
    accumulates pairwise exp(i(theta_i - theta_j)). Returns plv (M,n,n) and mean velocity (M,n)."""
    f = int(round(BASE_DT / dt))
    M, n = eps.shape
    rng = np.random.default_rng(seed)
    dw = 2 * math.pi * F0 * eps
    th = rng.uniform(0, 2 * math.pi, (M, n))
    Wb = W if W.ndim == 3 else None
    def coup(x):
        if Wb is None:
            s, c = np.sin(x), np.cos(x); return c * (s @ W.T) - s * (c @ W.T)
        return cpl(x, Wb)
    Ts = int(round(t_settle / BASE_DT)) * f; T = Ts + int(round(t_meas / BASE_DT)) * f
    sq = sigma * math.sqrt(dt); CH = _chunk(M, n)
    P = np.zeros((M, n, n), complex); V = np.zeros((M, n)); cp = 0; cv = 0
    for t in range(T):
        if t % CH == 0:
            xi = rng.standard_normal((min(CH, T - t), M, n))
        d = dw + K * coup(th); noise = sq * xi[t % CH]
        if method == 'euler': step = d * dt + noise
        else:
            thp = th + d * dt + noise
            step = 0.5 * (d + dw + K * coup(thp)) * dt + noise
        if t >= Ts:
            V += step / dt - dw; cv += 1
            if (t - Ts) % (sub * f) == 0:
                z = np.exp(1j * th); P += z[:, :, None] * np.conj(z[:, None, :]); cp += 1
        th += step
    return np.abs(P / cp), V / cv

def graph_W(G):
    return weight_matrix(G)[0]

def lesion_W(G, kind, target):
    """Physical cut, no renormalisation: W of the intact form with the cut link(s) set to zero.
    kind 'edge': target = (i, j) node indices; kind 'node': target = i, the cell keeps running but all its links are cut."""
    W = graph_W(G).copy()
    if kind == 'edge':
        i, j = target; assert W[i, j] > 0; W[i, j] = W[j, i] = 0.0
    elif kind == 'node':
        W[target, :] = 0.0; W[:, target] = 0.0
    return W
