from allocation import ReadingModel
from discourse.interpretation import interpret
from intent import estimate
from .generator import realize
from .prompts import context


def generate(question, complete, readings=None, pi=None, method="verbal",
             community=None, history=None, temperature=1., model=ReadingModel(),
             align=None, before=None):
    if readings is None:
        readings = interpret(question, complete)
    payload = context(question, readings)
    pi = estimate(question, readings, payload, complete, method, pi, community,
                  history, temperature, align, before)
    plan = model.best(pi)
    return readings, pi, plan, realize(payload, plan, complete)
