from dataclasses import replace
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from data.dataset import config
from evaluation.niau import evaluate, resolve
from evaluation.statistics import agreement, grouped_folds


def parameters(base, x):
    return replace(base, alpha=x[0], gamma=x[1], cost=x[2], prose_skip=x[2]*x[3],
                   structured_skip=x[2]*x[4], signpost_gain=x[5])


def fit(rows, base):
    ratings = np.array([int(r["satisfaction"]) for r in rows])
    times = np.log([r["time"] for r in rows])
    levels, y = np.unique(ratings, return_inverse=True)
    if len(levels) < 2 or not np.isfinite(times).all():
        raise ValueError("Multiple rating levels and positive times required")
    items = []
    for row in rows:
        pi = tuple(float(i == row["asker"]) for i in range(len(row["readings"])))
        a = row["answer"]
        labels = [i for i in resolve(a["labels"]) if i != "signpost"]
        items.append((pi, a["mode"], [] if a["mode"] == "clarify" else labels))

    def objective(x):
        model = parameters(base, x)
        utility = np.array([model.utility(*item) for item in items])
        cuts = np.r_[-np.inf, x[10], x[10] + np.cumsum(np.exp(x[11:])), np.inf]
        upper = expit(cuts[y+1] - x[6]*utility)
        lower = expit(cuts[y] - x[6]*utility)
        residual = (times - x[7] - x[8]*utility) / np.exp(x[9])
        return float(np.sum(-np.log(np.maximum(upper-lower, 1e-12)) + x[9] + residual**2/2))

    initial = [base.alpha, base.gamma, base.cost, base.prose_skip/base.cost,
               base.structured_skip/base.cost, base.signpost_gain, 1., times.mean(), -1., 0.,
               -1.] + [0.] * (len(levels)-2)
    bounds = [(.001, .999)] * 5 + [(-1, 1), (0, 100), (None, None), (-100, 0), (-8, 8),
                                   (-100, 100)] + [(-8, 8)] * (len(levels)-2)
    result = minimize(objective, initial, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(result.message)
    return parameters(base, result.x)


def cross_validate(rows, base):
    cfg = config("evaluation")
    scores, ratings, times = [], [], []
    for train, test in grouped_folds(rows, cfg["folds"], cfg["seed"]):
        model = fit(train, base)
        for row in test:
            answer = row["answer"]
            scores.append(evaluate(row["pi"], answer["mode"], answer["labels"], row["asker"], model))
            ratings.append(row["satisfaction"])
            times.append(-row["time"])
    return dict(satisfaction=agreement(scores, ratings), speed=agreement(scores, times))
