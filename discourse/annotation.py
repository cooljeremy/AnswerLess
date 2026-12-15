from .classification import classify
from .segmentation import segment


def annotate(question, readings, answer, complete, tokenizer):
    parts = segment(answer)
    result = classify(question, readings, parts, complete)
    result.update(text=answer, segments=parts,
                  tokens=[len(tokenizer.encode(s, add_special_tokens=False)) for s in parts])
    return result
