from allocation import ReadingModel


def resolve(labels):
    result = []
    following = None
    for label in reversed(labels):
        if label == "background":
            result.append(following)
        elif label in (None, "noop", "clarify"):
            result.append(None)
        elif type(label) is int:
            following = label
            result.append(label)
        elif label == "signpost":
            result.append("signpost")
        else:
            raise ValueError(label)
    return result[::-1]


def evaluate(pi, mode, labels, asker=None, model=ReadingModel()):
    segments = [x for x in resolve(labels) if x != "signpost"]
    if mode == "clarify":
        if any(type(x) is int for x in segments):
            raise ValueError("Mixed clarification and content")
        segments = []
    elif "signpost" in labels and mode == "focus":
        mode = "prose"
    return model.niau(pi, mode, segments, asker)
