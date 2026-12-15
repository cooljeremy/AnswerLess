from json import loads


def interpret(question, complete):
    readings = loads(complete("List distinct plausible interpretations of this question as a JSON "
                              "array of strings. Return only JSON.\n" + question))
    if not isinstance(readings, list) or not readings or any(
            not isinstance(r, str) or not r.strip() for r in readings):
        raise ValueError("Invalid interpretation space")
    return list(dict.fromkeys(readings))
