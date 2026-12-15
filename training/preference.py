from itertools import combinations
from evaluation.niau import evaluate
from intent import revealed


def pairs(row, model, margin):
    pi = row.get("pi") or revealed(len(row["readings"]), row["answers"])
    ranked = {}
    for answer in row["candidates"]:
        text = answer["text"].strip()
        if text:
            ranked[text] = evaluate(pi, answer["mode"], answer["labels"], model=model)
    for chosen, rejected in combinations(sorted(ranked, key=ranked.get, reverse=True), 2):
        gap = ranked[chosen] - ranked[rejected]
        if gap > 0 and gap >= margin:
            yield dict(prompt=row["question"], chosen=chosen, rejected=rejected, gap=gap)
