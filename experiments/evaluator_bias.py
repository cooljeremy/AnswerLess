from itertools import combinations
from json import dumps


def compare(question, variants, judge, asker=None):
    persona = "" if asker is None else f"The person who asked this question meant: {asker}. "
    for left, right in combinations(variants, 2):
        votes = []
        for a, b in ((left, right), (right, left)):
            payload = dumps([question, variants[a], variants[b]], ensure_ascii=False)
            choice = judge(persona + "Which answer better serves the asker? Return A, B or TIE only. "
                           + payload).strip().upper()
            votes.append({"A": a, "B": b, "TIE": None}[choice])
        yield dict(left=left, right=right, winner=votes[0] if votes[0] == votes[1] else None,
                   consistent=votes[0] == votes[1])
