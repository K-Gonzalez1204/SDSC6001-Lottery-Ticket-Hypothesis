import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lottery.models import apply_mask_to_model, weight_sparsity
from lottery.train import evaluate, select_best_epoch, train_with_validation


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


def make_data(n=24, seed=1):
    torch.manual_seed(seed)
    x = torch.randn(n, 4)
    y = (x[:, 0] > 0).long()
    return DataLoader(TensorDataset(x, y), batch_size=8)


class TrainTest(unittest.TestCase):
    def test_history_contains_train_and_val_only(self):
        model = ToyNet()
        history = train_with_validation(model, make_data(), make_data(12), epochs=3)
        self.assertEqual(history["epoch"], [1, 2, 3])
        self.assertEqual(len(history["train_loss"]), 3)
        self.assertEqual(len(history["val_accuracy"]), 3)
        self.assertNotIn("test_accuracy", history)

    def test_mask_is_enforced_after_training(self):
        model = ToyNet()
        mask = {name: torch.ones_like(param) for name, param in model.named_parameters() if "weight" in name}
        mask["fc.weight"][0, 0] = 0
        apply_mask_to_model(model, mask)
        history = train_with_validation(model, make_data(), make_data(12), epochs=2, mask=mask)
        self.assertEqual(model.fc.weight[0, 0].item(), 0.0)
        self.assertGreater(weight_sparsity(model), 0.0)
        self.assertEqual(len(history["val_accuracy"]), 2)

    def test_select_epoch_tie_prefers_earlier(self):
        history = {"val_accuracy": [10.0, 20.0, 20.0, 15.0]}
        self.assertEqual(select_best_epoch(history), 2)

    def test_evaluate_returns_loss_and_percent(self):
        model = ToyNet()
        loss, acc = evaluate(model, make_data(8), "cpu")
        self.assertGreaterEqual(loss, 0.0)
        self.assertGreaterEqual(acc, 0.0)


if __name__ == "__main__":
    unittest.main()
