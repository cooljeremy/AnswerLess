def score(reference, predicted):
    gold, found = set(reference), set(predicted)
    hits = len(gold & found)
    return dict(recall=hits / max(1, len(gold)), precision=hits / max(1, len(found)),
                f1=2 * hits / max(1, len(gold) + len(found)))
