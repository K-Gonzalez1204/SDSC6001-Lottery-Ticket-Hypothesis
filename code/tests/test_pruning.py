import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from lottery.models import capture_initial_state, weight_sparsity
from lottery.pruning import (
    ones_mask,
    prune_weights_global,
    rewind_to_initial_state,
    run_imp_from_dense,
    select_best_result,
)
from lottery.train import train_with_validation


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(x)


def make_data(n=16, seed=2):
    torch.manual_seed(seed)
    x = torch.randn(n, 2)
    y = (x[:, 0] > 0).long()
    return DataLoader(TensorDataset(x, y), batch_size=8)


class PruningTest(unittest.TestCase):
    def test_prune_exact_count_and_tie_order(self):
        model = ToyNet()
        with torch.no_grad():
            model.fc.weight.copy_(torch.tensor([[0.1, 0.1], [0.2, 0.3]]))
            model.fc.bias.zero_()
        mask = ones_mask(model)
        pruned = prune_weights_global(model, mask, 0.5)
        self.assertEqual(weight_sparsity(model) + 0.0, 0.0)
        self.assertEqual(int((pruned["fc.weight"] == 0).sum().item()), 2)
        self.assertEqual(pruned["fc.weight"][0, 0].item(), 0.0)
        self.assertEqual(pruned["fc.weight"][0, 1].item(), 0.0)

    def test_rewind_restores_bias_and_applies_mask(self):
        model = ToyNet()
        initial = capture_initial_state(model)
        with torch.no_grad():
            model.fc.weight.add_(5.0)
            model.fc.bias.add_(7.0)
        mask = ones_mask(model)
        mask["fc.weight"][0, 0] = 0
        rewind_to_initial_state(model, initial, mask)
        self.assertTrue(torch.equal(model.fc.weight[0, 1], initial["fc.weight"][0, 1]))
        self.assertEqual(model.fc.weight[0, 0].item(), 0.0)
        self.assertTrue(torch.equal(model.fc.bias, initial["fc.bias"]))

    def test_imp_returns_three_results_and_increasing_sparsity(self):
        model = ToyNet()
        initial = capture_initial_state(model)
        history = train_with_validation(model, make_data(), make_data(8), epochs=1)
        pruning_state = {k: v.clone() for k, v in model.state_dict().items()}
        results, masks = run_imp_from_dense(
            model,
            pruning_state,
            initial,
            history,
            make_data(),
            make_data(8),
            epochs=1,
            n_iterations=2,
            pruning_rate=0.5,
        )
        self.assertEqual(len(results), 3)
        self.assertEqual(len(masks), 3)
        self.assertLess(results[0]["sparsity"], results[1]["sparsity"])
        self.assertLess(results[1]["sparsity"], results[2]["sparsity"])
        self.assertIn("val_accuracy", results[0])

    def test_select_best_result_tie_prefers_earlier(self):
        results = [
            {"iteration": 0, "val_accuracy": 90.0},
            {"iteration": 1, "val_accuracy": 91.0},
            {"iteration": 2, "val_accuracy": 91.0},
        ]
        self.assertEqual(select_best_result(results), 1)


if __name__ == "__main__":
    unittest.main()
