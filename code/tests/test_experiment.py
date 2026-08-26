import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lottery.experiment import evaluate_locked_results, run_all, run_seed_training


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def fake_loaders():
    torch.manual_seed(3)
    x = torch.randn(16, 4)
    y = (x[:, 0] > 0).long()
    data = TensorDataset(x, y)
    return DataLoader(data, batch_size=8), DataLoader(data, batch_size=8)


class ExperimentTest(unittest.TestCase):
    def test_training_phase_never_accesses_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch("lottery.experiment.build_model", side_effect=lambda *_: ToyNet()):
                with patch("lottery.experiment.make_train_val_loaders", side_effect=lambda *_: fake_loaders()):
                    with patch(
                        "lottery.experiment.get_test_dataset",
                        side_effect=AssertionError("test accessed during training"),
                    ):
                        manifest = run_seed_training(
                            "LeNet300100",
                            0,
                            data_dir="__synthetic__",
                            output_dir=output,
                            max_epochs=2,
                            n_iterations=1,
                        )
            run_dir = output / "runs" / "LeNet300100" / "seed_0"
            self.assertTrue((run_dir / "run.json").is_file())
            self.assertTrue((run_dir / "models" / "winning_ticket.pt").is_file())
            self.assertTrue((run_dir / "models" / "random_reinit.pt").is_file())
            self.assertTrue((run_dir / "models" / "dense.pt").is_file())
            self.assertTrue((run_dir / "masks" / "best_mask.pt").is_file())
            data = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            self.assertIn("selected_epoch", data)
            self.assertIn("selected_iteration", data)
            self.assertIn("selected_sparsity", data)

    def test_evaluate_locked_results_writes_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch("lottery.experiment.build_model", side_effect=lambda *_: ToyNet()):
                with patch("lottery.experiment.make_train_val_loaders", side_effect=lambda *_: fake_loaders()):
                    run_seed_training(
                        "LeNet300100", 0, data_dir="__synthetic__", output_dir=output,
                        max_epochs=1, n_iterations=1,
                    )
            with patch("lottery.experiment.build_model", side_effect=lambda *_: ToyNet()):
                fake_test = TensorDataset(torch.randn(8, 4), torch.zeros(8, dtype=torch.long))
                with patch("lottery.experiment.get_test_dataset", return_value=fake_test):
                    call_count = 0
                    def counting_evaluate(*args, **kwargs):
                        nonlocal call_count
                        call_count += 1
                        return 0.0, 50.0
                    with patch("lottery.experiment.evaluate", side_effect=counting_evaluate):
                        records = evaluate_locked_results(
                            "LeNet300100", [0], data_dir="__synthetic__", output_dir=output
                        )
        self.assertEqual(len(records), 1)
        self.assertEqual(call_count, 3)
        self.assertIn("winning_ticket_test_acc", records[0])
        self.assertIn("delta_wt_minus_rr", records[0])

    def test_run_all_loads_test_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            calls = {"test": 0}
            def fake_test_dataset(*args, **kwargs):
                calls["test"] += 1
                return TensorDataset(
                    torch.randn(8, 4),
                    torch.zeros(8, dtype=torch.long),
                )
            with patch("lottery.experiment.run_seed_training", return_value={"seed": 0}):
                with patch("lottery.experiment.evaluate_locked_results", return_value=[]):
                    with patch("lottery.experiment.get_test_dataset", side_effect=fake_test_dataset):
                        run_all(
                            ["LeNet300100", "Conv2"],
                            seeds=[0],
                            data_dir="__synthetic__",
                            output_dir=output,
                            max_epochs=1,
                            n_iterations=1,
                        )
        self.assertEqual(calls["test"], 1)


if __name__ == "__main__":
    unittest.main()
