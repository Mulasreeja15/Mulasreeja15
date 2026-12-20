import unittest
from run import simulate, evaluate


class TestTriage(unittest.TestCase):
    def test_capacity(self):
        data = simulate()
        report = evaluate(data)
        for limit, rows in report["test"].items():
            for row in rows.values():
                self.assertEqual(row["alerts"], 30 * int(limit))
                self.assertLessEqual(row["hits"], row["frauds"])
                self.assertTrue(0 <= row["value_share"] <= 1)

    def test_selection(self):
        data = simulate()
        original = evaluate(data)["selected"]
        data.loc[data.day >= 90, "fraud"] = 1
        self.assertEqual(evaluate(data)["selected"], original)
