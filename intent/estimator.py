from .population import normalize, retrieve
from .sampling import sample
from .verbalized import verbalized


def estimate(question, readings, context, complete, method, pi, community,
             history, temperature, align=None, before=None):
    if pi is not None:
        result = normalize(pi)
    elif method == "verbal":
        result = verbalized(context, complete)
    elif method == "sample":
        result = sample(context, len(readings), complete)
    elif method == "retrieval" and community is not None and history is not None:
        if hasattr(history, "predict"):
            result = history.predict(question, readings, community, temperature, before)
        else:
            past = (r for r in history if before is None or r["created"] < before)
            result = retrieve(question, readings, community, past, temperature, align)
    else:
        raise ValueError("Unknown estimator or missing community history")
    if len(result) != len(readings):
        raise ValueError("One probability per reading required")
    return result
