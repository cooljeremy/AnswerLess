from data.dataset import config
from evaluation.calibration import calibration
from intent import revealed, normalize
from intent.calibration import fit_temperature


def validate(rows, development):
    temperature = fit_temperature((r["predicted_pi"], r["asker"]) for r in development
                                  if r.get("asker") is not None)
    samples = {name: [] for name in ("uniform", "population", "predicted", "calibrated")}
    for row in rows:
        target = row.get("asker")
        if target is None:
            continue
        k = len(row["readings"])
        predicted = row["predicted_pi"]
        samples["uniform"].append(([1/k] * k, target))
        samples["population"].append((revealed(k, row["answers"]), target))
        samples["predicted"].append((predicted, target))
        samples["calibrated"].append((normalize(predicted, temperature), target))
    return temperature, {key: calibration(values, config("evaluation")["bins"])
                         for key, values in samples.items()}
