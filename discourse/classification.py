from json import dumps, loads


def classify(question, readings, segments, complete):
    prompt = (
        'Return only JSON {"mode":"focus","labels":[]}. Use focus for ordinary text, '
        'prose for an opening guide to multiple readings, structured for reading-specific '
        'headings or list labels, clarify for a standalone clarifying question. '
        'Generic formatting does not count. Give one label per segment: zero-based integer '
        'reading ID for substantive content, "signpost" for a guide or pure routing heading, '
        '"background" for context, "noop" for asides, "clarify" for a clarification request. '
        'Label substantive list items with their reading ID.\n')
    result = loads(complete(prompt + dumps([question, readings, segments], ensure_ascii=False)))
    if result["mode"] not in ("focus", "prose", "structured", "clarify"):
        raise ValueError(result["mode"])
    if len(result["labels"]) != len(segments):
        raise ValueError("Segment count mismatch")
    for x in result["labels"]:
        if x not in ("signpost", "background", "noop", "clarify") and not (
                type(x) is int and 0 <= x < len(readings)):
            raise ValueError(x)
    return result
