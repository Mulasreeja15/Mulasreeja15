# GridCast

Compare hourly electricity demand with a 24-hour-ahead forecast, then inspect the errors and prediction intervals.

## Screenshots

<img width="32%" alt="Daily load" src="screen0.jpg"> <img width="32%" alt="Hourly errors" src="screen1.jpg"> <img width="32%" alt="Interval coverage" src="screen2.jpg"> 

Daily load · Hourly errors · Interval coverage

Download [explore.html](explore.html) and open it in a browser to explore these saved results offline.

A 24-hour-ahead load forecast with hourly updates. Gradient boosting cut mean absolute error by **34.3%** against the same hour last week across 8,757 observed test hours in 2018.


| Forecast | Mean absolute error |
| --- | ---: |
| Same hour last week | 2,642.7 |
| Gradient boosting | 1,737.5 |

The model sees hour, weekday, month, lagged loads and trailing averages. Only observations at least 24 hours old enter the features. A missing observation is carried forward for historical inputs only. Missing targets are excluded.

Training ends in June 2017. The next period through December 30 calibrates a symmetric interval using the 90th percentile of absolute residuals. On 2018 data, **89.04%** of observations fell inside the forecast ±4,055.2 load units. Coverage can shift as demand changes.

## Reproduce

Use Python 3.11 or 3.12 in this folder. The script verifies the [Darts energy dataset](https://github.com/unit8co/darts/blob/master/datasets/energy_dataset.csv) by checksum. An offline copy can be passed as the first argument.

    pip install -r requirements.txt
    python -m unittest
    python run.py

[Monthly metrics](metrics.json) and a local forecast.csv include the results. [First 48 test hours](sample.csv) show actuals, baseline and interval bounds.
