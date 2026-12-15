from generation.atg import generate


def compare(row, complete, model, index, temperature):
    question, readings = row["question"], row["readings"]
    prompts = {"default": "", "concise": "Be concise.",
               "community": row.get("guidelines", "Follow community answering conventions."),
               "clarify": "Ask for clarification when the question is ambiguous.",
               "broad": "Cover all readings: " + ", ".join(readings)}
    for name, prefix in prompts.items():
        yield name, complete((prefix + "\n" + question).strip())
    yield "cap", complete(question, limit=200)
    for name, method, temp in (("verbal", "verbal", 1.), ("sample", "sample", 1.),
                                ("retrieval", "retrieval", 1.), ("calibrated", "retrieval", temperature)):
        yield name, generate(question, complete, readings, method=method, model=model,
                             community=row["community"], history=index, temperature=temp,
                             before=row.get("created"))[-1]
