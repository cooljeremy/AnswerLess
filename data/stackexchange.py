import re
from json import dumps, loads


def parse(post):
    answers = sorted(post["answers"], key=lambda a: a["created"])
    if not answers:
        return None
    cues = []
    for field, pattern in (("comments", r"\b(i meant|to clarify|what i.m asking is|not .+ but)\b"),
                           ("edits", r"\b(edit|update|clarification)\b")):
        for event in post.get(field, []):
            if event["author"] == post["author"] and re.search(pattern, event["body"], re.I):
                if field == "comments" or event["created"] > answers[0]["created"]:
                    cues.append(event)
    if not cues:
        return None
    first = min(cues, key=lambda x: x["created"])
    return dict(question=post["original_question"], community=post["community"],
                created=post["created"], source="stackexchange", clarification=first["body"],
                answers=[a for a in answers if a["created"] < first["created"]])


def asker_intent(row, complete):
    payload = [row["question"], row["readings"], row["clarification"]]
    index = loads(complete("Map the asker's clarification to a zero-based reading ID or null. "
                           "Return JSON only. " + dumps(payload, ensure_ascii=False)))
    if index is not None and (type(index) is not int or not 0 <= index < len(row["readings"])):
        raise ValueError(index)
    return index
