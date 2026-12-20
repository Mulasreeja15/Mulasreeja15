# FraudWatch

Explore how a daily review limit changes which simulated transactions get flagged.

## Screenshots

<img width="32%" alt="Review budget" src="screen0.jpg"> <img width="32%" alt="Model comparison" src="screen1.jpg"> <img width="32%" alt="Flagged value" src="screen2.jpg"> 

Review budget · Model comparison · Flagged value

Download [explore.html](explore.html) and open it in a browser to explore these saved results offline.

A reproducible simulation of a capacity-constrained fraud queue. **60,000 synthetic transactions** cover 120 days. On day 90 the simulator changes the risk associated with foreign transactions to test a shift in behavior.


| Strategy at 10 daily reviews | Cases found out of 167 | Fraud value flagged |
| --- | ---: | ---: |
| Logistic regression by probability | 79 | 50.52% |
| Logistic regression by exposure | 49 | 51.12% |
| Gradient boosting by probability | 71 | 53.80% |
| Gradient boosting by exposure | 61 | 56.19% |

Exposure is the predicted fraud probability times the transaction amount. The strategy selected on validation was boosted exposure. It flagged the most value but found 18 fewer cases than logistic regression ranked by probability. Flagged amounts measure simulated exposure and do not establish actual savings.

## Reproduce

From this directory, use Python 3.11 or 3.12 and run the following.

    pip install -r requirements.txt
    python -m unittest
    python run.py

Train on the first 70 days, select by value share on the next 20 and report the last 30. [Results](metrics.json) compare 5, 10 and 20 daily reviews. Tests check capacity and ensure that changing test labels cannot change selection.
