from math import ceil, log, log1p


def depth(p, model):
    if p <= model.cost:
        return 0
    if not model.cost:
        return model.capacity
    return min(model.capacity, ceil(log(p / model.cost) / -log1p(-model.alpha) - 1e-13))


def ordered_units(model, pi, mode):
    units = ((model.marginal(p, c, mode), i)
             for i, p in enumerate(pi) for c in range(model.capacity))
    return tuple(i for w, i in sorted(units, key=lambda item: -item[0]) if w > 1e-14)
