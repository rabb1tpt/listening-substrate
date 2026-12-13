"""Make one demo dataset in the real file format, following the committed (secret-seeded) schedule.
Writes data/raw_blocks.csv with true conditions (operator side). Code it with schedule/blinding.py
before analysis. DEMO_EFFECT sets an injected open-minus-tin effect (default 0.03, so the demo shows a flag).
"""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from schedule.blinding import make_schedule, read_seed
from synth.blocks import simulate

HERE = os.path.dirname(__file__)
surf = json.load(open(os.path.join(HERE, '..', 'results', 'surfaces.json')))['fire24']
sched = make_schedule(read_seed(), 4)
is_open = np.array([r['condition'] == 'open' for r in sched])
effect = float(os.environ.get('DEMO_EFFECT', 0.03))
d = simulate(np.random.default_rng(2026), 4, surf, effect=effect, is_open=is_open)
os.makedirs(os.path.join(HERE, '..', 'data'), exist_ok=True)
with open(os.path.join(HERE, '..', 'data', 'raw_blocks.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['block', 'pair', 'condition', 'temp_c', 'vbat', 't_days', 'acc_obs', 'acc_sim'])
    for i, r in enumerate(sched):
        w.writerow([r['block'], r['pair'], r['condition'], f"{d['temp'][i]:.3f}", f"{d['vbat'][i]:.4f}",
                    f"{d['t_days'][i]:.3f}", f"{d['acc_obs'][i]:.5f}", f"{d['acc_sim'][i]:.5f}"])
print('wrote data/raw_blocks.csv with', len(sched), 'blocks, injected effect', effect)
