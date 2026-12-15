from math import log
import pandas as pd
import statsmodels.formula.api as smf
from evaluation.tail_mass import measure
from intent import revealed


def observations(rows, model):
    for row in rows:
        human = "answer" not in row
        answers = row["annotations"] if human else [row["answer"]]
        for idx, answer in enumerate(answers):
            pi = revealed(len(row["readings"]), row["answers"], idx if human else None)
            metrics = measure(pi, answer, model)
            for p, d in zip(pi, metrics["depth"]):
                yield dict(question=row["question"], community=row["community"], depth=d,
                           log_probability=log(p), tail_mass=metrics["tail_mass"],
                           breadth_excess=metrics["breadth_excess"])


def regression(rows, model):
    frame = pd.DataFrame(observations(rows, model))
    return smf.mixedlm("depth ~ log_probability", frame, groups="community",
                       re_formula="1", vc_formula={"question": "0 + C(question)"}).fit()
