import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lottery.config import (
    DATA_DIR,
    MAX_EPOCHS,
    MODELS,
    N_ITERATIONS,
    OUTPUT_DIR,
    SEEDS,
)
from lottery.experiment import run_all


def build_parser():
    parser = argparse.ArgumentParser(description="Run leak-free lottery ticket reproduction")
    parser.add_argument("--arch", action="append", choices=list(MODELS), default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    architectures = list(MODELS) if args.arch is None else args.arch
    seeds = args.seeds
    max_epochs = args.max_epochs
    iterations = args.iterations
    output_dir = args.output_dir
    if args.smoke:
        architectures = architectures[:1]
        seeds = seeds[:1]
        max_epochs = min(max_epochs, 2)
        iterations = min(iterations, 1)
        output_dir = Path(output_dir) / "smoke"
    manifests = run_all(
        architectures,
        seeds=seeds,
        data_dir=args.data_dir,
        output_dir=output_dir,
        max_epochs=max_epochs,
        n_iterations=iterations,
    )
    print(json.dumps(manifests, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
