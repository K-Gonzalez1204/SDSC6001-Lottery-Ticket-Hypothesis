import torch

from .models import apply_mask_to_model, weight_sparsity
from .train import train_with_validation


def ones_mask(model):
    return {
        name: torch.ones_like(param)
        for name, param in model.named_parameters()
        if "weight" in name
    }


def prune_weights_global(model, current_mask, pruning_rate):
    values = []
    ranges = []
    for name, param in model.named_parameters():
        if "weight" in name and name in current_mask:
            active = param.detach().view(-1)[current_mask[name].view(-1) > 0]
            values.append(active.abs())
            ranges.append((name, int(active.numel())))
    if not values:
        return {k: v.clone() for k, v in current_mask.items()}
    all_values = torch.cat(values)
    n_active = int(all_values.numel())
    n_prune = int(n_active * pruning_rate)
    if n_prune <= 0:
        return {k: v.clone() for k, v in current_mask.items()}
    sorted_indices = torch.argsort(all_values, stable=True)
    chosen = torch.zeros(n_active, dtype=torch.bool)
    chosen[sorted_indices[:n_prune]] = True
    new_mask = {k: v.clone() for k, v in current_mask.items()}
    offset = 0
    for name, count in ranges:
        if count:
            local = torch.nonzero(chosen[offset:offset + count], as_tuple=False).flatten()
            active_indices = torch.nonzero(
                current_mask[name].view(-1) > 0, as_tuple=False
            ).flatten()
            prune_positions = active_indices[local]
            new_mask[name].view(-1)[prune_positions] = 0
        offset += count
    return new_mask


def rewind_to_initial_state(model, initial_state, mask):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in initial_state:
                param.copy_(initial_state[name])
    if mask:
        apply_mask_to_model(model, mask)


def _result(iteration, history, mask, state_dict):
    return {
        "iteration": iteration,
        "sparsity": weight_sparsity_from_mask(mask),
        "val_accuracy": history["val_accuracy"][-1],
        "val_loss": history["val_loss"][-1],
        "state_dict": {k: v.clone() for k, v in state_dict.items()},
    }


def weight_sparsity_from_mask(mask):
    total = 0
    zeros = 0
    for value in mask.values():
        total += value.numel()
        zeros += int((value == 0).sum().item())
    return 100.0 * zeros / total if total else 0.0


def run_imp_from_dense(
    dense_model,
    pruning_state,
    initial_state,
    dense_history,
    train_loader,
    val_loader,
    epochs,
    n_iterations=8,
    pruning_rate=0.2,
    device="cpu",
):
    results = []
    masks = []
    current_mask = ones_mask(dense_model)
    masks.append({k: v.clone() for k, v in current_mask.items()})
    results.append(
        _result(0, dense_history, current_mask, dense_model.state_dict())
    )

    dense_model.load_state_dict(pruning_state)
    for iteration in range(1, n_iterations + 1):
        current_mask = prune_weights_global(dense_model, current_mask, pruning_rate)
        rewind_to_initial_state(dense_model, initial_state, current_mask)
        history = train_with_validation(
            dense_model,
            train_loader,
            val_loader,
            epochs,
            mask=current_mask,
            device=device,
        )
        results.append(
            _result(iteration, history, current_mask, dense_model.state_dict())
        )
        masks.append({k: v.clone() for k, v in current_mask.items()})
    return results, masks


def select_best_result(results):
    best = 0
    best_acc = results[0]["val_accuracy"]
    for idx, result in enumerate(results):
        if result["val_accuracy"] > best_acc:
            best_acc = result["val_accuracy"]
            best = idx
    return best
