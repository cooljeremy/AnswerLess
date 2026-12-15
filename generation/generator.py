from .prompts import planned


def realize(payload, plan, complete):
    return complete(planned(payload, plan))


def candidates(question, readings, complete, count=4):
    from .atg import generate
    yield complete(question)
    yield complete("Be concise.\n" + question)
    yield complete("Cover every interpretation: " + ", ".join(readings) + "\n" + question)
    for _ in range(count):
        yield generate(question, complete, readings)[-1]
