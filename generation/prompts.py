from json import dumps
from allocation.planner import blocks


def context(question, readings):
    return dumps(dict(question=question, readings=dict(enumerate(readings))), ensure_ascii=False)


def planned(payload, plan):
    instruction = {
        "clarify": "Ask one short disambiguating question only. Do not answer yet.",
        "focus": "Answer directly without a signpost or headings.",
        "prose": "Start with one short sentence distinguishing the readings. Use plain prose.",
        "structured": "Use descriptive headings identifying the readings as signposts."
    }[plan.mode]
    return (instruction + " Use the question's language. Follow the ordered "
            "[reading ID, segment count] blocks exactly. Each segment is one sentence on "
            "its own line. Do not print IDs or add extra content.\n" + payload +
            "\nBlocks: " + dumps(blocks(plan)))
