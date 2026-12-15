from collections import Counter
from heapq import nlargest
from math import isfinite, sqrt
import re


def normalize(weights, temperature=1.):
    weights = tuple(weights)
    if not weights or any(w < 0 or not isfinite(w) for w in weights):
        raise ValueError("Invalid weights")
    peak = max(weights)
    if not peak or not 0 < temperature < float("inf"):
        raise ValueError("Expected positive mass and temperature")
    scaled = [(w / peak) ** (1 / temperature) for w in weights]
    return tuple(w / sum(scaled) for w in scaled)


def revealed(k, answers, exclude=None, smoothing=.5, temperature=1.):
    counts = [smoothing] * k
    for index, labels in enumerate(answers):
        if index == exclude:
            continue
        valid = {i for i in labels if i is not None and 0 <= i < k}
        for i in valid:
            counts[i] += 1 / len(valid)
    return normalize(counts, temperature)


def sampled(k, draws):
    return revealed(k, ([i] for i in draws), smoothing=0)


def vector(text):
    return Counter(re.findall(r"[\u4e00-\u9fff]|[a-z0-9_]+", text.casefold()))


def similarity(a, b):
    dot = sum(v * b[key] for key, v in a.items())
    return dot / (sqrt(sum(v*v for v in a.values()) * sum(v*v for v in b.values())) or 1)


def retrieve(question, readings, community, history, temperature=1., align=None):
    query = vector(question)
    targets = list(map(vector, readings))
    candidates = (row for row in history if row["community"] == community
                  and row["question"] != question)
    nearest = nlargest(20, candidates, key=lambda r: similarity(query, vector(r["question"])))
    answers = []
    for row in nearest:
        mapping = []
        for label in row["readings"]:
            if align:
                mapping.append(align(label, readings))
            else:
                source = vector(label)
                scores = [similarity(source, target) for target in targets]
                mapping.append(scores.index(max(scores)) if max(scores) else None)
        answers.extend([mapping[i] for i in ids if i is not None and 0 <= i < len(mapping)]
                       for ids in row["answers"])
    return revealed(len(readings), answers, temperature=temperature)
