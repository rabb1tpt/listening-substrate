"""Frozen logistic readout: trained once on calibration data, then hashed and never retrained."""
import hashlib, json
import numpy as np
from scipy.special import expit

def fit(X, y, l2=1e-2, iters=50):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):  # Newton steps on L2-penalised log-likelihood
        p = expit(Z @ w)
        g = Z.T @ (p - y) + l2 * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return {'mu': mu.tolist(), 'sd': sd.tolist(), 'w': w.tolist()}

def accuracy(X, y, ro):
    mu, sd, w = (np.asarray(ro[k]) for k in ('mu', 'sd', 'w'))
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    return float(((expit(Z @ w) > 0.5) == y).mean())

def digest(ro):
    return hashlib.sha256(json.dumps(ro, sort_keys=True).encode()).hexdigest()
