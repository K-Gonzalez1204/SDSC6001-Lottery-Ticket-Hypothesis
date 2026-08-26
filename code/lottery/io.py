import csv
import json
from pathlib import Path

import torch


def write_json(path, value) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_records_csv(path, records) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def save_state_dict(path, state_dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, target)


def load_state_dict(path) -> dict:
    return torch.load(Path(path), map_location="cpu")
