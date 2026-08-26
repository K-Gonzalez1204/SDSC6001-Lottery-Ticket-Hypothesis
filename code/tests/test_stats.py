import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from lottery.stats import bootstrap_ci, mean_std, summarize_metrics


class StatsTest(unittest.TestCase):
    def test_mean_std_sample(self):
        mean, std = mean_std([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(std, 1.0)

    def test_bootstrap_ci_ordered_and_reproducible(self):
        values = [90.0, 91.0, 92.0, 93.0, 94.0]
        first = bootstrap_ci(values, seed=20260802, n_boot=100)
        second = bootstrap_ci(values, seed=20260802, n_boot=100)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])

    def test_summarize_metrics(self):
        records = [
            {"winning_ticket_test_acc": 90.0, "random_reinit_test_acc": 88.0},
            {"winning_ticket_test_acc": 91.0, "random_reinit_test_acc": 87.0},
        ]
        summary = summarize_metrics(records)
        self.assertIn("winning_ticket_test_acc", summary)
        self.assertIn("mean", summary["winning_ticket_test_acc"])
        self.assertIn("ci_low", summary["winning_ticket_test_acc"])


if __name__ == "__main__":
    unittest.main()
