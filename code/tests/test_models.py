import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch

from lottery.models import (
    Conv2,
    LeNet300100,
    apply_mask_to_model,
    build_model,
    capture_initial_state,
    set_seed,
    total_parameters,
    weight_sparsity,
)


class ModelTest(unittest.TestCase):
    def test_parameter_counts(self):
        self.assertEqual(total_parameters(LeNet300100()), 266610)
        self.assertEqual(total_parameters(Conv2()), 421642)

    def test_forward_shapes(self):
        x = torch.randn(4, 1, 28, 28)
        self.assertEqual(LeNet300100()(x).shape, (4, 10))
        self.assertEqual(Conv2()(x).shape, (4, 10))

    def test_initial_state_contains_all_parameters(self):
        model = LeNet300100()
        state = capture_initial_state(model)
        self.assertEqual(set(state), dict(model.named_parameters()).keys())
        self.assertTrue(any("bias" in name for name in state))

    def test_same_seed_same_weights(self):
        set_seed(7)
        first = build_model("LeNet300100", 7)
        second = build_model("LeNet300100", 7)
        self.assertTrue(torch.equal(first.fc1.weight, second.fc1.weight))

    def test_mask_applies_to_weights_only(self):
        model = LeNet300100()
        bias_before = model.fc1.bias.detach().clone()
        mask = {name: torch.ones_like(param) for name, param in model.named_parameters() if "weight" in name}
        mask["fc1.weight"][0, 0] = 0
        apply_mask_to_model(model, mask)
        self.assertEqual(model.fc1.weight[0, 0].item(), 0.0)
        self.assertTrue(torch.equal(model.fc1.bias, bias_before))
        self.assertAlmostEqual(weight_sparsity(model), 1.0 / 266610 * 100.0, places=3)


if __name__ == "__main__":
    unittest.main()
