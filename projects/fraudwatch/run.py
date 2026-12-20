"""Compare fraud triage strategies at fixed daily review capacity."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score


def simulate(seed=42):
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(120), 500)
    n = len(day)
    amount = rng.lognormal(4, 1.1, n).clip(1, 3000)
    device = rng.binomial(1, 0.12, n)
    abroad = rng.binomial(1, 0.08, n)
    attempts = rng.poisson(1, n)
    risk = (
        -6.5
        + 0.35 * (np.log(amount) - 4)
        + 1.2 * device
        + 1.0 * abroad
        + 1.9 * device * abroad
        + 0.55 * attempts
        + 1.5 * (attempts >= 4)
        + 1.3 * (day >= 90) * abroad
    )
    return pd.DataFrame(
        dict(
            day=day,
            amount=amount,
            new_device=device,
            foreign=abroad,
            attempts=attempts,
            fraud=rng.binomial(1, 1 / (1 + np.exp(-risk))),
        )
    )


def evaluate(frame):
    train = frame[frame.day < 70]
    val = frame[(frame.day >= 70) & (frame.day < 90)]
    test = frame[frame.day >= 90]
    cols = ["amount", "new_device", "foreign", "attempts"]
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression()),
        "boosted": HistGradientBoostingClassifier(
            random_state=42,
            max_leaf_nodes=10,
            min_samples_leaf=100,
            early_stopping=False,
        ),
    }
    for model in models.values():
        model.fit(train[cols], train.fraud)

    def compare(data, capacity):
        result = {}
        for key, model in models.items():
            prob = model.predict_proba(data[cols])[:, 1]
            for mode, score in [("risk", prob), ("exposure", prob * data.amount)]:
                queue = (
                    data.assign(score=score)
                    .sort_values("score", ascending=False, kind="stable")
                    .groupby("day")
                    .head(capacity)
                )
                fraud = data[data.fraud == 1]
                found = queue[queue.fraud == 1]
                result[key + "_" + mode] = dict(
                    alerts=len(queue),
                    frauds=len(fraud),
                    hits=len(found),
                    precision=round(len(found) / len(queue), 4),
                    recall=round(len(found) / len(fraud), 4),
                    value_share=round(
                        float(found.amount.sum() / fraud.amount.sum()), 4
                    ),
                    model_ap=round(float(average_precision_score(data.fraud, prob)), 4),
                )
        return result

    validation = compare(val, 10)
    winner = max(validation, key=lambda k: validation[k]["value_share"])
    return dict(
        selected=winner,
        validation=validation,
        test={str(n): compare(test, n) for n in (5, 10, 20)},
    )


if __name__ == "__main__":
    report = evaluate(simulate())
    Path("metrics.json").write_text(json.dumps(report, indent=2))
    print(report["selected"], report["test"]["10"])
