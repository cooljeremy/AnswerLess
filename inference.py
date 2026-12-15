from argparse import ArgumentParser
from dataclasses import asdict
from allocation import ReadingModel
from data.dataset import config, records, save
from data.preprocessing import prepare
from discourse.annotation import annotate
from discourse.interpretation import interpret
from generation.atg import generate
from generation.backbone import Backbone
from generation.generator import candidates
from intent.retrieval import CommunityIndex


def run(args):
    cfg = config("model")
    model = ReadingModel(**config("allocation"))
    complete = Backbone(cfg)
    history = CommunityIndex(records(args.history), cfg["encoder"], cfg["top_k"]) if args.history else None
    for row in records(args.input):
        if args.task in ("reddit", "stackexchange"):
            prepared = prepare(row, args.task, complete, complete.tokenizer)
            if prepared:
                yield prepared
            continue
        question = row["question"]
        readings = row.get("readings") or interpret(question, complete)
        if args.task == "candidates":
            texts = dict.fromkeys(candidates(question, readings, complete))
            annotated = [annotate(question, readings, t, complete, complete.tokenizer) for t in texts]
            yield dict(row, readings=readings, candidates=annotated)
            continue
        if args.task == "direct":
            text = complete(question)
        else:
            _, pi, plan, text = generate(question, complete, readings, row.get("pi") if
                                         args.method == "provided" else None, args.method,
                                         row.get("community"), history, cfg["intent_temperature"],
                                         model, before=row.get("created"))
            row.update(predicted_pi=pi, plan=asdict(plan))
        answer = annotate(question, readings, text, complete, complete.tokenizer)
        yield dict(row, readings=readings, answer=answer)


def main():
    parser = ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--task", choices=["reddit", "stackexchange", "candidates", "direct", "atg"],
                        default="atg")
    parser.add_argument("--method", choices=["provided", "verbal", "sample", "retrieval"], default="verbal")
    parser.add_argument("--history")
    args = parser.parse_args()
    save(args.output, run(args))


if __name__ == "__main__":
    main()
