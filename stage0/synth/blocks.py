"""Step 2: block-level synthetic 'hardware' data for stage0-01 (tin vs open, 6-hour blocks).

Every number marked GUESS is a modelling guess, not a measurement.
"""
import numpy as np

BLOCK_H = 6
NOISE = dict(drift_rw=0.001,     # GUESS: breadboard contact drift, accuracy random walk per block
             handling=0.002,     # GUESS: jump in accuracy whenever the board is handled at a swap
             unmodelled=0.002)   # GUESS: per-block model error the simulation never captures

def surface(beta, T, dV):
    b = np.asarray(beta); t = T - 25
    return b[0] + b[1]*t + b[2]*dV + b[3]*t*t + b[4]*dV*dV + b[5]*t*dV

def simulate(rng, weeks, surf, effect=0.0, dT_tin=0.0, battery='regulated', swap_on_tin=False,
             noise_scale=1.0, is_open=None):
    """Return dict of arrays: pair, is_open, temp_logged, vbat_logged, t_days, acc_obs, acc_sim."""
    n = weeks * 7 * (24 // BLOCK_H)
    first_open = rng.integers(0, 2, n // 2) == 1
    if is_open is None:
        is_open = np.empty(n, bool); is_open[0::2] = first_open; is_open[1::2] = ~first_open
    is_open = np.asarray(is_open, bool)
    pair = np.repeat(np.arange(n // 2), 2)
    # room temperature, hourly: diurnal +-2 C (GUESS) plus weather AR(1) (GUESS)
    hours = n * BLOCK_H
    th = np.arange(hours)
    weather = np.zeros(hours); e = rng.normal(0, 0.15, hours)
    for i in range(1, hours): weather[i] = 0.99 * weather[i-1] + e[i]
    room = 22 + 2.0 * np.sin(2*np.pi*(th - 9)/24) + weather
    # tin: thermal mass, first-order lag tau = 1.5 h (GUESS), plus an offset in confound scenarios
    tin = np.empty(hours); tin[0] = room[0]; a = 1 - np.exp(-1/1.5)
    for i in range(1, hours): tin[i] = tin[i-1] + a * (room[i] - tin[i-1])
    tin += dT_tin
    room_b = room.reshape(n, BLOCK_H).mean(1); tin_b = tin.reshape(n, BLOCK_H).mean(1)
    T = np.where(is_open, room_b, tin_b)
    # battery: 4xAA NiMH pack 5.4 V -> 4.8 V over 72 h, swapped every 3 days (GUESS)
    t_days = (np.arange(n) * BLOCK_H + BLOCK_H/2) / 24
    if swap_on_tin:
        # confound: the operator swaps the pack whenever the board goes into the tin
        age = np.zeros(n); last = 0.0
        for i in range(n):
            if not is_open[i] and (i == 0 or is_open[i-1]): last = i * BLOCK_H
            age[i] = i * BLOCK_H + BLOCK_H/2 - last
        age = np.minimum(age, 72)
    else:
        age = (np.arange(n) * BLOCK_H + BLOCK_H/2) % 72
    vbat = 5.4 - 0.6 * age / 72
    if battery == 'regulated':
        dV = 0.02 * (vbat - 5.0)          # oscillators on a regulated rail: tiny line sensitivity (GUESS)
    else:
        dV = vbat - 5.0                    # oscillators straight off the pack
    ns = noise_scale
    drift = np.cumsum(rng.normal(0, NOISE['drift_rw']*ns, n))
    swaps = np.r_[False, is_open[1:] != is_open[:-1]]
    drift += np.cumsum(swaps * rng.normal(0, NOISE['handling']*ns, n))
    acc_true = surface(surf['beta_hw'], T, dV) + drift + effect * is_open + rng.normal(0, NOISE['unmodelled']*ns, n)
    acc_obs = acc_true + rng.normal(0, np.sqrt(0.25 / (BLOCK_H*3600/0.05)), n)   # 432,000 trials per block
    temp_logged = T + rng.normal(0, 0.05, n)
    vbat_logged = vbat + rng.normal(0, 0.005, n)
    dV_logged = 0.02*(vbat_logged-5.0) if battery == 'regulated' else vbat_logged - 5.0
    acc_sim = surface(surf['beta_sim'], temp_logged, dV_logged)
    return dict(pair=pair, is_open=is_open, temp=temp_logged, vbat=vbat_logged, t_days=t_days,
                acc_obs=acc_obs, acc_sim=acc_sim)
