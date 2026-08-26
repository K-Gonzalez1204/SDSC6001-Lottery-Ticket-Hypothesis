import torch
from torch import nn

from .config import LEARNING_RATE, MOMENTUM
from .models import apply_mask_to_model


def evaluate(model, loader, device="cpu"):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss_sum += criterion(outputs, targets).item() * inputs.size(0)
            correct += (outputs.argmax(1) == targets).sum().item()
            total += inputs.size(0)
    return loss_sum / total, 100.0 * correct / total


def train_epoch(model, loader, criterion, optimizer, mask, device="cpu"):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        if mask:
            apply_mask_to_model(model, mask)
        loss_sum += loss.item() * inputs.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        total += inputs.size(0)
    return loss_sum / total, 100.0 * correct / total


def train_with_validation(
    model,
    train_loader,
    val_loader,
    epochs,
    mask=None,
    lr=LEARNING_RATE,
    momentum=MOMENTUM,
    device="cpu",
):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, mask, device
        )
        val_loss, val_acc = evaluate(model, val_loader, device)
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)
    return history


def select_best_epoch(history):
    best_epoch = 1
    best_acc = history["val_accuracy"][0]
    for epoch, acc in enumerate(history["val_accuracy"], start=1):
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
    return best_epoch
