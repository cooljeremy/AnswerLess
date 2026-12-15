from json import loads
from .population import normalize


def verbalized(context, complete):
    return normalize(loads(complete("Return only a JSON array of intent probabilities "
                                    "in reading ID order.\n" + context)))
