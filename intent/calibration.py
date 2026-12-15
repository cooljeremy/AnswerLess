from math import log, exp
from scipy.optimize import minimize_scalar
from .population import normalize


def fit_temperature(development):
    rows = list(development)
    if not rows:
        raise ValueError("Empty calibration set")

    def loss(x):
        return -sum(log(max(normalize(pi, exp(x))[target], 1e-12)) for pi, target in rows)

    return exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x)
