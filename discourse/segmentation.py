import re


def segment(answer):
    return [s.strip() for s in re.split(r"\n+|(?<=[.!?])\s+|(?<=[。！？])", answer) if s.strip()]
