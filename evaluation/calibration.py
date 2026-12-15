import numpy as np


def calibration(rows, bins=10):
    errors, confidence, correct = [], [], []
    for pi, target in rows:
        p = np.asarray(pi, dtype=float)
        errors.append(np.sum((p - np.eye(len(p))[target]) ** 2))
        confidence.append(p.max())
        correct.append(p.argmax() == target)
    if not errors:
        raise ValueError("Missing targets")
    delta = np.array(confidence) - np.array(correct)
    groups = np.minimum((np.array(confidence) * bins).astype(int), bins - 1)
    ece = np.abs(np.bincount(groups, weights=delta)).sum() / len(errors)
    return dict(brier=float(np.mean(errors)), accuracy=float(np.mean(correct)), ece=float(ece))
