import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import (
    BATCH_SIZE,
    DATA_DIR,
    MAX_EPOCHS,
    N_ITERATIONS,
    OUTPUT_DIR,
    RANDOM_SEED_OFFSET,
    SEEDS,
    STATS_SEED,
)
from .data import get_test_dataset, make_train_val_loaders
from .io import load_state_dict, save_state_dict, write_json, write_records_csv
from .models import (
    apply_mask_to_model,
    build_model,
    capture_initial_state,
    set_seed,
)
from .pruning import (
    ones_mask,
    rewind_to_initial_state,
    run_imp_from_dense,
    select_best_result,
)
from .stats import summarize_metrics
from .train import evaluate, select_best_epoch, train_with_validation


def run_seed_training(
    architecture,
    seed,
    data_dir=DATA_DIR,
    output_dir=OUTPUT_DIR,
    max_epochs=MAX_EPOCHS,
    n_iterations=N_ITERATIONS,
    device="cpu",
):
    run_dir = Path(output_dir) / "runs" / architecture / f"seed_{seed}"
    model_dir = run_dir / "models"
    mask_dir = run_dir / "masks"

    set_seed(seed)
    train_loader, val_loader = make_train_val_loaders(seed, data_dir)
    model = build_model(architecture, seed)
    initial_state = capture_initial_state(model)

    selection_history = train_with_validation(
        model, train_loader, val_loader, max_epochs, device=device
    )
    selected_epoch = select_best_epoch(selection_history)
    pruning_state = {k: v.clone() for k, v in model.state_dict().items()}

    rewind_to_initial_state(model, initial_state, ones_mask(model))
    dense_history = train_with_validation(
        model, train_loader, val_loader, selected_epoch, device=device
    )
    dense_state = {k: v.clone() for k, v in model.state_dict().items()}

    results, masks = run_imp_from_dense(
        model,
        pruning_state,
        initial_state,
        dense_history,
        train_loader,
        val_loader,
        selected_epoch,
        n_iterations=n_iterations,
        device=device,
    )
    selected_iteration = select_best_result(results)
    selected = results[selected_iteration]
    best_mask = masks[selected_iteration]

    random_model = build_model(architecture, seed + RANDOM_SEED_OFFSET)
    apply_mask_to_model(random_model, best_mask)
    random_history = train_with_validation(
        random_model,
        train_loader,
        val_loader,
        selected_epoch,
        mask=best_mask,
        device=device,
    )

    save_state_dict(model_dir / "winning_ticket.pt", selected["state_dict"])
    save_state_dict(model_dir / "random_reinit.pt", random_model.state_dict())
    save_state_dict(model_dir / "dense.pt", dense_state)
    save_state_dict(mask_dir / "best_mask.pt", best_mask)

    manifest = {
        "architecture": architecture,
        "seed": seed,
        "selected_epoch": selected_epoch,
        "selected_iteration": selected_iteration,
        "selected_sparsity": selected["sparsity"],
        "dense_val_accuracy": dense_history["val_accuracy"][-1],
        "winning_val_accuracy": selected["val_accuracy"],
        "random_val_accuracy": random_history["val_accuracy"][-1],
        "test_accessed": False,
        "imp_summary": [
            {
                "iteration": result["iteration"],
                "sparsity": result["sparsity"],
                "val_accuracy": result["val_accuracy"],
            }
            for result in results
        ],
    }
    write_json(run_dir / "run.json", manifest)
    return manifest


def _load_test_loader(data_dir):
    test_dataset = get_test_dataset(data_dir)
    return DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


def _evaluate_model(strategy, architecture, seed, run_dir, test_loader, device):
    model = build_model(architecture, seed)
    path = run_dir / "models" / f"{strategy}.pt"
    model.load_state_dict(load_state_dict(path))
    _, accuracy = evaluate(model, test_loader, device)
    return accuracy


def evaluate_locked_results(
    architecture,
    seeds,
    data_dir=DATA_DIR,
    output_dir=OUTPUT_DIR,
    device="cpu",
    test_loader=None,
):
    if test_loader is None:
        test_loader = _load_test_loader(data_dir)
    records = []
    for seed in seeds:
        run_dir = Path(output_dir) / "runs" / architecture / f"seed_{seed}"
        record = {"architecture": architecture, "seed": seed}
        record["winning_ticket_test_acc"] = _evaluate_model(
            "winning_ticket", architecture, seed, run_dir, test_loader, device
        )
        record["random_reinit_test_acc"] = _evaluate_model(
            "random_reinit", architecture, seed, run_dir, test_loader, device
        )
        record["dense_test_acc"] = _evaluate_model(
            "dense", architecture, seed, run_dir, test_loader, device
        )
        record["delta_wt_minus_rr"] = (
            record["winning_ticket_test_acc"] - record["random_reinit_test_acc"]
        )
        records.append(record)

    output = Path(output_dir) / architecture
    output.mkdir(parents=True, exist_ok=True)
    write_records_csv(output / "final_metrics.csv", records)
    write_json(output / "final_metrics.json", {
        "records": records,
        "summary": summarize_metrics(records),
        "stats_seed": STATS_SEED,
    })
    return records


def run_all(
    architectures,
    seeds=SEEDS,
    data_dir=DATA_DIR,
    output_dir=OUTPUT_DIR,
    max_epochs=MAX_EPOCHS,
    n_iterations=N_ITERATIONS,
    device="cpu",
):
    manifests = []
    for architecture in architectures:
        for seed in seeds:
            manifests.append(
                run_seed_training(
                    architecture,
                    seed,
                    data_dir=data_dir,
                    output_dir=output_dir,
                    max_epochs=max_epochs,
                    n_iterations=n_iterations,
                    device=device,
                )
            )
    test_loader = _load_test_loader(data_dir)
    for architecture in architectures:
        evaluate_locked_results(
            architecture,
            seeds,
            output_dir=output_dir,
            device=device,
            test_loader=test_loader,
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "manifest.json", {
        "architectures": architectures,
        "seeds": seeds,
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "max_epochs": max_epochs,
        "n_iterations": n_iterations,
        "run_count": len(manifests),
        "test_accessed": True,
    })
    return manifests
