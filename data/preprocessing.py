from discourse.annotation import annotate
from discourse.interpretation import interpret
from . import reddit, stackexchange


def prepare(post, source, complete, tokenizer):
    row = {"reddit": reddit.parse, "stackexchange": stackexchange.parse}[source](post)
    if not row or not row["answers"]:
        return None
    readings = interpret(row["question"], complete)
    annotations = [annotate(row["question"], readings, a["body"], complete, tokenizer)
                   for a in row["answers"]]
    row.update(readings=readings, annotations=annotations,
               answers=[[i for i in a["labels"] if type(i) is int] for a in annotations])
    if source == "stackexchange":
        row["asker"] = stackexchange.asker_intent(row, complete)
    return row
