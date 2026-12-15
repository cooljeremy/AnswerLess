import json
from pathlib import Path

import yaml


def config(name):
    path = Path(__file__).resolve().parents[1] / "configs" / (name + ".yaml")
    return yaml.safe_load(path.read_text(encoding="utf8"))


def records(path):
    with open(path, encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save(path, rows):
    with open(path, "w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
