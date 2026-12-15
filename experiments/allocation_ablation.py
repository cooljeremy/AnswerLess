from generation.prompts import planned, context


def ladder(question, readings, pi, model, complete):
    order = sorted(range(len(pi)), key=pi.__getitem__, reverse=True)
    distribution = ", ".join(f"{readings[i]} ({pi[i]:.0%})" for i in order)
    informed = question + "\nLikely interpretations: " + distribution
    cost = informed + "\nReading time is limited. Off-intent text costs the reader time."
    plan = planned(context(question, readings), model.best(pi))
    return {name: complete(prompt) for name, prompt in
            (("default", question), ("pi", informed), ("cost", cost), ("plan", cost + "\n" + plan))}
