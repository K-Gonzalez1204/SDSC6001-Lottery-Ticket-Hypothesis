import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

from .config import BATCH_SIZE, DATA_DIR, VAL_SIZE


def get_train_dataset(data_dir=DATA_DIR):
    return datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )


def get_test_dataset(data_dir=DATA_DIR):
    return datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )


def split_train_val(dataset, val_size=VAL_SIZE, seed=0):
    generator = torch.Generator().manual_seed(seed)
    lengths = [len(dataset) - val_size, val_size]
    return random_split(dataset, lengths, generator=generator)


def make_loader(dataset, batch_size=BATCH_SIZE, shuffle=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def make_train_val_loaders(seed, data_dir=DATA_DIR):
    dataset = get_train_dataset(data_dir)
    val_size = min(VAL_SIZE, len(dataset) // 5)
    train_subset, val_subset = split_train_val(dataset, val_size, seed)
    train_loader = make_loader(train_subset, BATCH_SIZE, True, seed)
    val_loader = make_loader(val_subset, BATCH_SIZE, False, seed)
    return train_loader, val_loader
