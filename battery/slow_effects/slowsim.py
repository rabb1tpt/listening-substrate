"""Slow classical effects for the battery simulator (battery-02). Extends bsim.simulate; slow=None is the old fast-only model (bitwise identical output).
Every constant is labelled: [DS] datasheet-derived, [LIT] literature range, [GUESS] guess (swept by the strength multiplier s or by the named sweeps).
s multiplies every gain that converts a slow variable into a change of cell dynamics (alphaT, alphaV, A_DA, sigma_th, sigma_h, beta_h); the physical drivers (power, time constants) are not scaled.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from bsim import DT, DET, N_IND, N_TRIAL
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'stage0'))
from sim.oscillators import F0

W0 = 2 * math.pi * F0
BASE = dict(
    cells_per_chip=6,        # [DS] hex Schmitt inverter package (SN74HC14), 6 gates share a die
    dT_idle=0.5,             # degC chip self-heating at idle. [DS] RthJA 60.7 (PDIP, JEDEC board) to 151.7 (TSSOP) degC/W, TI SN74HC14 sec 5.4; DeltaICC up to 108 uA per input near mid-supply (Nexperia 74HC_HCT14); 6 gates x ~0.1 mA x 5 V = 3 mW -> 0.2-0.5 K. Value is [GUESS] within that range
    tau_chip=40.0,           # s [GUESS] (DIP-14 ~1 g x 0.8 J/gK x ~60-100 K/W = 50-80 s; die alone much faster)
    dT_board=1.0, tau_board=300.0,   # degC, s: breadboard + chips + Pico in the tin [GUESS]
    dT_tin=3.0, tau_tin=5400.0,      # degC, s: tin warm-up. tau 1.5 h reuses the Stage 0 block model (stage0/synth/blocks.py) [GUESS]
    alphaT=5e-4,             # fractional frequency per degC. [LIT] Tiwari, Electronic Design 2010: 74HC14 + NP0 + metal film oscillator 'no better than 1%/degC', frequency rises with T; Stage 0 used -150e-6 [GUESS]; geometric-ish middle [GUESS]
    alphaT_cell_sd=0.3,      # relative cell-to-cell spread of alphaT [GUESS]
    m_c=0.1, m_d=0.3,        # fractional chip power change from link dissipation (scaled by K/150) and from injected drive power (A/250)^2 [GUESS]
    alphaV=0.010,            # fractional frequency per volt of supply (Stage 0 value) [GUESS]
    R_out=0.5, tau_rail=0.2, # ohm, s: shared rail impedance incl. wires/breadboard rails, regulator load transient [GUESS]
    I_cell=1e-4, I_pico_stim=3e-3,   # A per cell idle (about DeltaICC scale, Nexperia) and A extra Pico load while a stimulus is on [GUESS]
    ripple_mV=5.0, ripple_hz=100.0,  # supply ripple amplitude and frequency (rectified mains) [GUESS]
    A_DA=0.005, da_tau=(0.5, 5.0, 50.0), da_w=(0.4, 0.35, 0.25),  # dielectric absorption 0.05% (PP film) / 0.2-0.5% (PET) / 0.6% (C0G ceramic) / 2.5% (X7R) per Vishay 40301; multi-exponential split and taus [GUESS]; 0.5% used
    sigma_th=3e-4, tau_th=100.0,     # threshold drift: fractional frequency, s [GUESS]
    sigma_h=0.01, tau_h=100.0, beta_h=3e-3,  # hysteresis drift (coupling-gain multiplier), its tempco per degC [GUESS]
    sigma_amb=0.3, tau_amb=1800.0,   # ambient-in-tin random drift, degC, s [GUESS]
)

def make_slow(s=1.0, t_on=1800.0, only=None, alphaT_sign=1.0, **over):
    p = dict(BASE); p.update(over)
    p['s'] = float(s); p['t_on'] = float(t_on); p['only'] = only; p['alphaT_sign'] = alphaT_sign
    return p

def on(slow, comp):
    return slow['only'] is None or comp in slow['only']

def simulate_slow(W, s1, s2, resp, proto, K, sigma, seed, slow=None):
    amp, win, nwin = proto['amp'], proto['win'], proto['nwin']
    C, T, _ = amp.shape
    M, n, _ = W.shape
    rng = np.random.default_rng(seed)
    eps = np.repeat(rng.normal(0, 0.005, (N_IND, n)), N_TRIAL, axis=0)
    dw = 2 * math.pi * F0 * eps
    th = np.broadcast_to(rng.uniform(0, 2 * math.pi, (M, n)), (C, M, n)).copy()
    phi0 = rng.uniform(0, 2 * math.pi, (M, 2))
    cells = [s1, s2]; resp = np.array(resp)
    acc = np.zeros((C, M, nwin, len(resp), 2), complex)
    vel = np.zeros((C, M, nwin)); cnt = np.zeros((C, nwin))
    sq = sigma * math.sqrt(DT)
    active_amp = amp.any(axis=(0, 2)); active_win = (win >= 0).any(axis=0)
    CH = 2000
    if slow is not None:
        P = slow; s = P['s']
        rs = np.random.default_rng(seed + 99991)          # separate stream: fast-model random numbers are unchanged
        nchip = -(-n // P['cells_per_chip']); chip_of = np.arange(n) // P['cells_per_chip']
        Pm = np.zeros((n, nchip)); Pm[np.arange(n), chip_of] = 1.0; Pm /= Pm.sum(0, keepdims=True)
        aT = P['alphaT_sign'] * P['alphaT'] * s * (1 + P['alphaT_cell_sd'] * rs.standard_normal((M, n)))   # (M, n), common across conditions
        aV = P['alphaV'] * s
        rowsum = W.sum(-1)                                  # (M, n)
        rinv = 1.0 / np.maximum(rowsum, 1e-9)
        Tc = np.zeros((C, M, nchip)); Tb = np.zeros((C, M)); dV = np.zeros((C, M))
        u = np.zeros((3, C, M, n)); da_tau = np.array(P['da_tau'])[:, None, None, None]; da_w = np.array(P['da_w'])[:, None, None, None]
        xth = rs.standard_normal((M, n)) * P['sigma_th'] * s * (1 if on(P, 'thresh') else 0)
        xh = rs.standard_normal((M, n)) * P['sigma_h'] * s * (1 if on(P, 'thresh') else 0)
        xamb = rs.standard_normal(M) * P['sigma_amb'] * (1 if on(P, 'thermal') else 0)
        xamb_start = xamb.copy()
        rip_ph = rs.uniform(0, 2 * math.pi, M)
        tin = P['dT_tin'] * (np.exp(-P['t_on'] / P['tau_tin']) - np.exp(-(P['t_on'] + np.arange(T) * DT) / P['tau_tin']))   # deviation of tin temp since protocol start
        tin = tin * (1 if on(P, 'thermal') else 0)
        OUN = 10                                            # OU / ambient update every 10 steps
        th_dec = math.exp(-OUN * DT / P['tau_th']); th_sd = P['sigma_th'] * s * math.sqrt(1 - th_dec ** 2) * (1 if on(P, 'thresh') else 0)
        h_dec = math.exp(-OUN * DT / P['tau_h']); h_sd = P['sigma_h'] * s * math.sqrt(1 - h_dec ** 2) * (1 if on(P, 'thresh') else 0)
        a_dec = math.exp(-OUN * DT / P['tau_amb']); a_sd = P['sigma_amb'] * math.sqrt(1 - a_dec ** 2) * (1 if on(P, 'thermal') else 0)
        da_dec = None
        th_on, rail_on, da_on, thr_on = on(P, 'thermal'), on(P, 'rail'), on(P, 'da'), on(P, 'thresh')
        stimcell = np.zeros((C, 1, n)); mc = P['m_c'] * K / 150.0
        Ppwr_ref = 1.0
    for t in range(T):
        if t % CH == 0:
            xi = rng.standard_normal((min(CH, T - t), M, n))
        s_, c_ = np.sin(th), np.cos(th)
        Ws = (W @ s_[..., None])[..., 0]; Wc = (W @ c_[..., None])[..., 0]
        cpl = c_ * Ws - s_ * Wc
        if slow is None:
            d = dw + K * cpl
        else:
            Tcell = Tc[:, :, chip_of]                       # (C, M, n)
            g = 1.0 + xh[None] + (P['beta_h'] * s * Tcell if thr_on else 0.0)
            d = dw + K * g * cpl
        phi = DET[None, :] * (t * DT) + phi0
        if active_amp[t]:
            for ch in (0, 1):
                a = amp[:, t, ch]
                if a.any():
                    d[:, :, cells[ch]] += a[:, None] * np.sin(phi[None, :, ch] - th[:, :, cells[ch]])
        if slow is not None:
            pull = (d - dw) / W0                           # fractional frequency pull from coupling and drive
            # slow frequency shifts
            Tn = Tb[:, :, None] + tin[t] + xamb[None, :, None] + Tcell
            sh = aT[None] * Tn
            if rail_on:
                rip = aV * P['ripple_mV'] * 1e-3 * np.sin(2 * math.pi * P['ripple_hz'] * t * DT + rip_ph)
                sh = sh + dV[:, :, None] * aV + rip[None, :, None]
            if da_on:
                sh = sh - P['A_DA'] * s * (da_w * u).sum(0)
            if thr_on:
                sh = sh + xth[None]
            d = d + W0 * sh
        step = d * DT + sq * xi[t % CH][None]
        if active_win[t]:
            for ci in range(C):
                w = win[ci, t]
                if w >= 0:
                    rel = th[ci][:, resp][:, :, None] - phi[:, None, :]
                    acc[ci, :, w] += np.exp(1j * rel)
                    vel[ci, :, w] += (step[ci][:, resp] / DT - dw[:, resp]).mean(-1)
                    cnt[ci, w] += 1
        if slow is not None:
            # power per cell, relative to idle = 1
            e = (rowsum[None] - c_ * Wc - s_ * Ws) * rinv[None] * 0.5     # 0 locked .. 1 antiphase
            ad = np.zeros((C, 1, n))
            if active_amp[t]:
                for ch in (0, 1):
                    ad[:, 0, cells[ch]] += amp[:, t, ch]
            Pw = 1.0 + mc * e + P['m_d'] * (ad / 250.0) ** 2   # (C, M, n)
            Pchip = Pw @ Pm                                  # (C, M, nchip)
            Tc += (DT / P['tau_chip']) * (-Tc + P['dT_idle'] * (Pchip - 1.0)) if th_on else 0.0
            Tb += (DT / P['tau_board']) * (-Tb + P['dT_board'] * (Pw.mean(-1) - 1.0)) if th_on else 0.0
            if rail_on:
                stim = (amp[:, t, :].any(-1)).astype(float)   # (C,)
                dI = P['I_cell'] * (Pw - 1.0).sum(-1) + P['I_pico_stim'] * stim[:, None]
                dV += (DT / P['tau_rail']) * (-dV - P['R_out'] * dI)
            if da_on:
                u += (DT / da_tau) * (pull[None] - u)
            if t % OUN == 0:
                z = rs.standard_normal((3, M, n)) if (thr_on or th_on) else None
                xth = xth * th_dec + th_sd * z[0] if thr_on else xth
                xh = xh * h_dec + h_sd * z[1] if thr_on else xh
                xamb = xamb * a_dec + a_sd * z[2][:, 0] if th_on else xamb
        th += step
    plv = np.abs(acc / np.maximum(cnt, 1)[:, None, :, None, None]).mean(3)
    v = vel / np.maximum(cnt, 1)[:, None, :]
    plv = plv.reshape(C, N_IND, N_TRIAL, nwin, 2).mean(2)
    v = v.reshape(C, N_IND, N_TRIAL, nwin).mean(2)
    return plv, v
