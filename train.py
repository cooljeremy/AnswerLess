from argparse import ArgumentParser
from allocation import ReadingModel
from data.dataset import config, records
from training.allodpo import train


def main():
    parser = ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--held-out", nargs="+")
    args = parser.parse_args()
    cfg = config("training")
    if args.held_out:
        cfg["held_out"] = args.held_out
    train(records(args.input), config("model"), cfg, ReadingModel(**config("allocation")), args.output)


if __name__ == "__main__":
    main()
