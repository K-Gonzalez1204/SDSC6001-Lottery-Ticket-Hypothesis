import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

from run_lottery_reproduction import build_parser


class CliTest(unittest.TestCase):
    def test_default_seeds_and_models(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.seeds, [0, 1, 2, 3, 4])
        self.assertIsNone(args.arch)
        self.assertFalse(args.smoke)

    def test_parse_arch_and_seeds(self):
        args = build_parser().parse_args(
            ["--arch", "LeNet300100", "--seeds", "0", "2", "--smoke"]
        )
        self.assertEqual(args.arch, ["LeNet300100"])
        self.assertEqual(args.seeds, [0, 2])
        self.assertTrue(args.smoke)


if __name__ == "__main__":
    unittest.main()
