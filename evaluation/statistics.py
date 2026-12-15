import numpy as np
from scipy.stats import kendalltau


def agreement(x, y):
    result = kendalltau(x, y, nan_policy="omit")
    return dict(tau=float(result.statistic), p=float(result.pvalue))


def grouped_folds(rows, folds=5, seed=42):
    questions = sorted({r["question"] for r in rows})
    if len(questions) < folds:
        raise ValueError("Insufficient distinct questions")
    np.random.default_rng(seed).shuffle(questions)
    for i in range(folds):
        held = set(questions[i::folds])
        yield [r for r in rows if r["question"] not in held], [r for r in rows if r["question"] in held]
