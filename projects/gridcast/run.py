"""Predict hourly load 24 hours ahead, with a separate calibration window."""

from pathlib import Path
import hashlib, sys, json
from urllib.request import urlopen
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

URL = (
    "https://raw.githubusercontent.com/unit8co/darts/master/datasets/energy_dataset.csv"
)
SHA = "6ccdba32b23e4ebb7fa4dc31b93848ea778e5c918007a5ebbb6fa2cc993886c5"


def features(y):
    history = y.ffill()
    x = pd.DataFrame(index=y.index)
    x["hour"] = y.index.hour
    x["weekday"] = y.index.weekday
    x["month"] = y.index.month
    for delay in (24, 48, 168, 336):
        x[f"lag{delay}"] = history.shift(delay)
    x["mean24"] = history.shift(24).rolling(24).mean()
    x["mean168"] = history.shift(24).rolling(168).mean()
    return x


def run(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unrecognized data")
    from io import BytesIO

    y = pd.read_csv(BytesIO(raw), index_col="time", parse_dates=["time"])[
        "total load actual"
    ].asfreq("h")
    x = features(y)
    valid = x.notna().all(axis=1) & y.notna()
    train = valid & (y.index < "2017-07-01")
    cal = valid & (y.index >= "2017-07-01") & (y.index < "2017-12-31")
    test = valid & (y.index >= "2018-01-01")
    assert y[train].index.max() < y[cal].index.min() and y[cal].index.max() <= y[
        test
    ].index.min() - pd.Timedelta(hours=24)
    model = HistGradientBoostingRegressor(
        max_iter=160, random_state=42, early_stopping=False
    ).fit(x[train], y[train])
    errors = abs(y[cal] - model.predict(x[cal]))
    q = np.quantile(errors, 0.90, method="higher")
    out = pd.DataFrame(
        dict(actual=y[test], weekly=x.lag168[test], forecast=model.predict(x[test]))
    )
    out["lower"] = out.forecast - q
    out["upper"] = out.forecast + q

    def metrics(df):
        return dict(
            hours=len(df),
            weekly_mae=round(float(abs(df.actual - df.weekly).mean()), 1),
            model_mae=round(float(abs(df.actual - df.forecast).mean()), 1),
            coverage=round(float(df.actual.between(df.lower, df.upper).mean()), 4),
        )

    summary = dict(
        overall=metrics(out),
        half_width=round(float(q), 1),
        monthly={str(k): metrics(d) for k, d in out.groupby(out.index.month)},
    )
    Path("metrics.json").write_text(json.dumps(summary, indent=2))
    out.round(2).to_csv("forecast.csv")
    print(summary["overall"])


if __name__ == "__main__":
    run(
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urlopen(URL, timeout=90).read()
    )
