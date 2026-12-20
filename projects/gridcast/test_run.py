import unittest
import pandas as pd
import numpy as np
from run import features


class TestForecast(unittest.TestCase):
    def test_no_future_data(self):
        y = pd.Series(
            np.arange(500.0), index=pd.date_range("2018-01-01", periods=500, freq="h")
        )
        before = features(y).iloc[450]
        y.iloc[427:] = -500
        pd.testing.assert_series_equal(before, features(y).iloc[450])
        self.assertEqual(before.lag24, 426)
