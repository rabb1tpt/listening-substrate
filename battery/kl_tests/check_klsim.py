"""Code check (not test data): simulate_battery(euler, 1 ms) must equal bsim.simulate bit for bit on a battery-01 config."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..'))
from bsim import network_stack, simulate
from protocols import PROTOCOLS
from klsim import simulate_battery
W, s1, s2, resp = network_stack('cube8', 'shuffled', seed=1000)
p = PROTOCOLS['ANTIC']()
a = simulate(W, s1, s2, resp, p, 150.0, 0.25, 777 * 8 + 3)
b = simulate_battery(W, s1, s2, resp, p, 150.0, 0.25, 777 * 8 + 3)
print('plv equal', np.array_equal(a[0], b[0]), 'vel equal', np.array_equal(a[1], b[1]))
assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
