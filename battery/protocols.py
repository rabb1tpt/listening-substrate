"""Stimulus timelines for the battery (see protocol.yaml). All times in seconds, dt = 1 ms."""
import numpy as np
from bsim import DT, AMP

def _blank(C, secs, nwin):
    T = int(round(secs / DT))
    return dict(amp=np.zeros((C, T, 2), np.float32), win=-np.ones((C, T), np.int16), nwin=nwin, T=T)

def _on(p, c, ch, t0, dur, a):
    p['amp'][c, int(round(t0 / DT)):int(round((t0 + dur) / DT)), ch] = a

def _w(p, c, w, t0, dur):
    p['win'][c, int(round(t0 / DT)):int(round((t0 + dur) / DT))] = w

def hab():
    p = _blank(1, 51.0, 16)
    _w(p, 0, 0, 0.5, 1.5)
    for k in range(12):
        t = 2.0 + 2 * k; _on(p, 0, 0, t, 1.0, AMP['test']); _w(p, 0, 1 + k, t, 1.0)
    t = 2.0 + 24 - 1 + 3          # 3 s rest after the last tone ends (last ends at 25 s)
    _on(p, 0, 0, t, 1.0, AMP['test']); _w(p, 0, 13, t, 1.0)        # w13 at 28-29 s
    _on(p, 0, 1, 30.0, 1.0, AMP['strong'])                           # novel strong tone at s2
    _on(p, 0, 0, 32.0, 1.0, AMP['test']); _w(p, 0, 14, 32.0, 1.0)   # dishabituation test
    _on(p, 0, 0, 49.0, 1.0, AMP['test']); _w(p, 0, 15, 49.0, 1.0)  # recovery at 49-50 s (16 s after w14 ends; ~20 s after the novel tone)
    p['names'] = ['hab']
    return p

SENS_DELAYS = [0.2, 2.0, 10.0]
def sens():
    p = _blank(6, 15.0, 2)
    names = []
    for i, d in enumerate(SENS_DELAYS):
        for j, kind in enumerate(['sens', 'ctrl']):
            c = 2 * i + j; names.append(f'{kind}_{d}')
            _w(p, c, 0, 0.5, 1.5)
            if kind == 'sens': _on(p, c, 1, 2.0, 1.0, AMP['strong'])
            t = 3.0 + d; _on(p, c, 0, t, 1.0, AMP['weak']); _w(p, c, 1, t, 1.0)
    p['names'] = names
    return p

COND_TESTS = [0.5, 5.0, 20.0]
def cond():
    p = _blank(3, 51.0, 5)
    names = ['paired', 'unpaired', 'cs_alone']
    for c, kind in enumerate(names):
        _w(p, c, 0, 0.2, 1.3)
        _on(p, c, 1, 1.6, 1.0, AMP['weak']); _w(p, c, 1, 1.6, 1.0)      # pretest CS
        for k in range(8):
            t = 4.0 + 3 * k
            if kind == 'paired': _on(p, c, 0, t, 1.0, AMP['strong']); _on(p, c, 1, t, 1.0, AMP['weak'])
            elif kind == 'unpaired': _on(p, c, 0, t, 1.0, AMP['strong']); _on(p, c, 1, t + 1.5, 1.0, AMP['weak'])
            else: _on(p, c, 1, t, 1.0, AMP['weak'])
        end = 4.0 + 3 * 7 + 2.5      # 27.5 s, after the last unpaired CS
        for i, d in enumerate(COND_TESTS):
            t = end + d; _on(p, c, 1, t, 1.0, AMP['weak']); _w(p, c, 2 + i, t, 1.0)
    p['names'] = names
    return p

def antic():
    p = _blank(2, 11.5, 2)
    rng = np.random.default_rng(404)
    jit = rng.uniform(0.2, 0.6, 14)
    for c, kind in enumerate(['periodic', 'jittered']):
        _w(p, c, 0, 0.5, 1.4)
        times = 2.0 + (np.arange(15) * 0.4 if kind == 'periodic' else np.concatenate([[0], np.cumsum(jit)]))
        for t in times: _on(p, c, 0, t, 0.05, AMP['kick'])
        _w(p, c, 1, times[-1] + 0.4, 0.1)
    p['names'] = ['periodic', 'jittered']
    return p

PROTOCOLS = dict(HAB=hab, SENS=sens, COND=cond, ANTIC=antic)
