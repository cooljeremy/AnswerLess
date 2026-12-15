from itertools import groupby


def strategies(model, pi):
    from .utility import Plan
    plans = [model.allocate(pi, mode) for mode in ("focus", "prose", "structured")]
    return plans + [Plan("clarify", (), model.clarification())]


def blocks(plan):
    return [(i, len(list(group))) for i, group in groupby(plan.segments)]
