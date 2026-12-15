def skip_cost(model, mode):
    return {"focus": model.cost, "prose": model.prose_skip,
            "structured": model.structured_skip}[mode]


def threshold(model, mode):
    skip = skip_cost(model, mode)
    return skip / (1 - model.cost + skip)
