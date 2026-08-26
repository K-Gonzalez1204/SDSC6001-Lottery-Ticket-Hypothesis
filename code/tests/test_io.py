import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch

from lottery.config import (
    BATCH_SIZE,
    BOOTSTRAP_N,
    DATA_DIR,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODELS,
    MOMENTUM,
    N_ITERATIONS,
    OUTPUT_DIR,
    PRUNING_RATE,
    RANDOM_SEED_OFFSET,
    SEEDS,
    STATS_SEED,
    VAL_SIZE,
)
from lottery.io import (
    load_state_dict,
    save_state_dict,
    write_json,
    write_records_csv,
)


class IoTest(unittest.TestCase):
    def test_config_defaults(self):
        self.assertEqual(BATCH_SIZE, 60)
        self.assertEqual(LEARNING_RATE, 0.0012)
        self.assertEqual(MOMENTUM, 0.9)
        self.assertEqual(MAX_EPOCHS, 30)
        self.assertEqual(VAL_SIZE, 10_000)
        self.assertEqual(PRUNING_RATE, 0.2)
        self.assertEqual(N_ITERATIONS, 8)
        self.assertEqual(SEEDS, [0, 1, 2, 3, 4])
        self.assertEqual(STATS_SEED, 20260802)
        self.assertEqual(BOOTSTRAP_N, 2000)
        self.assertEqual(RANDOM_SEED_OFFSET, 10_000)
        self.assertEqual(set(MODELS), {"LeNet300100", "Conv2"})
        self.assertTrue(DATA_DIR.name == "data")
        self.assertTrue(OUTPUT_DIR.name == "lottery_ticket")

    def test_write_json_creates_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "manifest.json"
            write_json(path, {"seed": 0, "epoch": MAX_EPOCHS})
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["epoch"], 30)

    def test_write_records_csv_creates_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.csv"
            write_records_csv(path, [{"seed": 0, "test_acc": 96.0}])
            self.assertIn("test_acc", path.read_text(encoding="utf-8"))

    def test_state_dict_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            value = {"x": torch.tensor([1.0, 2.0])}
            save_state_dict(path, value)
            loaded = load_state_dict(path)
            self.assertTrue(torch.equal(loaded["x"], value["x"]))


if __name__ == "__main__":
    unittest.main()
