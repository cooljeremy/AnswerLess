from allocation.signposting import threshold
from .niau import resolve


def measure(pi, annotation, model):
    labels = resolve(annotation["labels"])
    tokens = annotation["tokens"]
    if len(tokens) != len(labels):
        raise ValueError("Token counts must align with segments")
    mode = annotation["mode"]
    cutoff = threshold(model, mode) if mode != "clarify" else 0
    depth = [0] * len(pi)
    lengths = [0] * len(pi)
    for i, size in zip(labels, tokens):
        if type(i) is int:
            depth[i] += 1
            lengths[i] += size
    tail = sum(n for p, n in zip(pi, lengths) if p < cutoff)
    return dict(depth=depth, token_depth=lengths, tail_mass=tail / max(1, sum(tokens)),
                breadth_excess=sum(d > 0 for d in depth) -
                len(set(model.allocate(pi, "focus").segments)))
