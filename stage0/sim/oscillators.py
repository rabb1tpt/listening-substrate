"""Reduced phase model of a board of coupled 74HC14 RC relaxation oscillators.

Why a phase model: each cell is a limit-cycle oscillator; with resistive coupling
that is weak compared with the cell's own RC charging, the standard reduction keeps
only each cell's phase, with a coupling term that depends on phase differences
(Kuramoto form, sine coupling). Real relaxation oscillators have a sharper,
non-sinusoidal phase response, so this is a simplification and a guess; the point
of Stage 0A is to rehearse the pipeline, not to predict the hardware exactly.

Simulated in the frame rotating at the nominal frequency f0, so the time step only
has to resolve the slow dynamics (detuning, coupling, pulses), not each 0.67 ms cycle.
"""
import numpy as np

F0 = 1500.0          # nominal cell frequency, Hz (R about 10 kOhm, C about 68 nF; guess)
WIN = 0.050          # task window, s (Page: 50 ms per trial)
PULSE = 0.010        # task pulse, s (Page: 10 ms)
DT = 0.0005          # integration step, s

class Params:
    """One parameter draw for one physical board (or for its simulation)."""
    def __init__(self, n, rng, eps_sd=0.005, alphaT_mean=-150e-6, alphaT_sd=50e-6,
                 alphaV=0.010, alphaV_sd=0.002, K=60.0, pulse_amp=120.0, noise=0.25):
        # eps: per-cell frequency error from R and C tolerance after trimming/selection (guess: 0.5%)
        self.eps = rng.normal(0, eps_sd, n)
        # alphaT: fractional frequency change per deg C (C0G + metal film + HC14 thresholds; guess)
        self.alphaT = rng.normal(alphaT_mean, alphaT_sd, n)
        # alphaV: fractional frequency change per volt of supply (HC14 threshold ratio drifts; guess)
        self.alphaV = rng.normal(alphaV, alphaV_sd, n)
        self.K = K                  # coupling scale, rad/s, mean total per cell (guess)
        self.pulse_amp = pulse_amp  # task pulse, rad/s frequency kick on the input cell
        self.noise = noise          # phase diffusion, rad / sqrt(s) (jitter; guess)

    def perturbed(self, rng, eps_err=0.0005, alphaT_rel=0.3, alphaV_rel=0.3, K_rel=0.05):
        """A simulation's view of this board: fitted on calibration data, so close but not exact."""
        q = object.__new__(Params)
        q.eps = self.eps + rng.normal(0, eps_err, self.eps.size)
        q.alphaT = self.alphaT * (1 + rng.normal(0, alphaT_rel)) + rng.normal(0, 10e-6, self.eps.size)
        q.alphaV = self.alphaV * (1 + rng.normal(0, alphaV_rel))
        q.K = self.K * (1 + rng.normal(0, K_rel)); q.pulse_amp = self.pulse_amp; q.noise = self.noise
        return q

def run(W, plist, bits, T, V, Vnom, rng, in_cell=0):
    """Simulate B boards in parallel (one Params per row) over the bit sequence.

    T, V: arrays of shape (B,) - temperature (C) and supply (V) for each row.
    Returns features of shape (B, n_trials, n_cells + n_links).
    """
    B = len(plist); n = W.shape[0]
    iu = np.array(np.nonzero(np.triu(W))).T
    eps = np.array([p.eps for p in plist]); aT = np.array([p.alphaT for p in plist]); aV = np.array([p.alphaV for p in plist])
    K = np.array([p.K for p in plist])[:, None]; A = np.array([p.pulse_amp for p in plist]); sig = np.array([p.noise for p in plist])[:, None]
    frac = eps + aT * (np.asarray(T)[:, None] - 25.0) + aV * (np.asarray(V)[:, None] - Vnom)
    omega = 2 * np.pi * F0 * frac                     # detuning in the rotating frame, rad/s
    theta = rng.uniform(0, 2*np.pi, (B, n))
    steps = int(round(WIN / DT)); pst = int(round(PULSE / DT))
    t = 0.0; feats = np.empty((B, len(bits), n + len(iu)))
    tot_prev = 2*np.pi*F0*t + theta
    sq = np.sqrt(DT)
    for k, b in enumerate(bits):
        s = 1.0 if b else -1.0
        for st in range(steps):
            diff = theta[:, None, :] - theta[:, :, None]            # theta_j - theta_i
            dth = omega + K * (W[None] * np.sin(diff)).sum(-1)
            if st < pst: dth[:, in_cell] += s * A
            theta = theta + dth * DT + sig * sq * rng.standard_normal((B, n))
            t += DT
        tot = 2*np.pi*F0*t + omega*0 + theta
        counts = np.floor(tot / (2*np.pi)) - np.floor(tot_prev / (2*np.pi))
        tot_prev = tot
        pd = np.angle(np.exp(1j * (theta[:, iu[:, 1]] - theta[:, iu[:, 0]])))
        feats[:, k, :n] = counts - F0 * WIN
        feats[:, k, n:] = pd
    return feats

def targets(bits):
    b = np.asarray(bits, int)
    y = np.zeros_like(b); y[2:] = b[1:-1] ^ b[:-2]
    return y
