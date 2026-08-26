import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest

import torch
from torch.utils.data import Dataset

from lottery.data import make_loader, make_train_val_loaders, split_train_val


class ToyDataset(Dataset):
    def __init__(self, size=100):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.tensor([float(index)]), torch.tensor(int(index % 3))


class DataTest(unittest.TestCase):
    def test_split_is_disjoint_and_fixed(self):
        left, right = split_train_val(ToyDataset(100), val_size=20, seed=3)
        left_idx = set(left.indices)
        right_idx = set(right.indices)
        self.assertEqual(len(left_idx), 80)
        self.assertEqual(len(right_idx), 20)
        self.assertTrue(left_idx.isdisjoint(right_idx))

    def test_split_reproducible(self):
        left1, right1 = split_train_val(ToyDataset(100), val_size=20, seed=3)
        left2, right2 = split_train_val(ToyDataset(100), val_size=20, seed=3)
        self.assertEqual(left1.indices, left2.indices)
        self.assertEqual(right1.indices, right2.indices)

    def test_loader_is_loader(self):
        dataset = ToyDataset(30)
        loader = make_loader(dataset, batch_size=10, shuffle=True, seed=5)
        self.assertEqual(len(loader), 3)

    def test_make_train_val_loaders_uses_split(self):
        fake = ToyDataset(100)
        with patch("lottery.data.get_train_dataset", return_value=fake):
            train_loader, val_loader = make_train_val_loaders(0, data_dir="__synthetic__")
        self.assertEqual(len(train_loader.dataset), 80)
        self.assertEqual(len(val_loader.dataset), 20)


if __name__ == "__main__":
    unittest.main()
