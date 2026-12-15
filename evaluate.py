from argparse import ArgumentParser
from allocation import ReadingModel
from data.dataset import config, records, save
from evaluation.niau import evaluate
from evaluation.tail_mass import measure
from evaluation.nugget_recall import score
from intent import revealed


def report(row, model):
    answer = row["answer"]
    pi = row.get("pi") or revealed(len(row["readings"]), row["answers"], row.get("exclude"))
    args = (pi, answer["mode"], answer["labels"])
    result = dict(question=row["question"], niau=evaluate(*args, model=model))
    if row.get("asker") is not None:
        result["asker_niau"] = evaluate(*args, asker=row["asker"], model=model)
    if "tokens" in answer:
        result.update(measure(pi, answer, model))
    if "nuggets" in answer and "nuggets" in row:
        result["nuggets"] = score(row["nuggets"], answer["nuggets"])
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    model = ReadingModel(**config("allocation"))
    save(args.output, (report(row, model) for row in records(args.input)))


if __name__ == "__main__":
    main()
