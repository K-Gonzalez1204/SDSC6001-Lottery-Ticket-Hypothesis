# Lottery Ticket Hypothesis Reproduction

This repository is a compact, leak-free reproduction of the lottery-ticket
hypothesis (LTH) on MNIST. It implements iterative magnitude pruning (IMP)
for two small models, `LeNet300100` and `Conv2`, and compares the selected
sparse initialization with a random re-initialization and a dense baseline.
The project is intended for inspecting the protocol and running a small
course-scale experiment, not for making a general claim about all neural
networks.

## What is measured

For each architecture and random seed, training uses the MNIST training split
and a fixed validation split to select the training epoch and pruning result.
The test set is held out until all training and selection are complete. It is
loaded once for the final comparison, and each run's `run.json` records
`test_accessed: false` during training. The aggregate manifest records the
single final test evaluation with `test_accessed: true`.

The implementation follows the central experimental idea in Frankle and
Carbin, *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural
Networks* (ICLR 2019): a dense network is trained, weights are pruned by
magnitude, and surviving weights are rewound to their original initialization.
This repository is a student/course reproduction and adaptation; it is not the
authors' implementation and makes no novelty or official-reproduction claim.

## Data

MNIST is downloaded automatically by `torchvision` when it is first needed.
The default destination is the repository-relative `data/` directory (with
files under `data/MNIST/raw/`). Pass `--data-dir PATH` to use another local
cache. The dataset is not redistributed in this repository.

## Install

Use Python 3.10 or newer in a virtual environment, then install the three
runtime dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run

The smoke run downloads MNIST if necessary and performs one architecture, one
seed, two epochs, and one pruning iteration. It writes temporary results under
`output/lottery_ticket/smoke/` and is the practical first check:

```powershell
python code/run_lottery_reproduction.py --smoke
```

The default full run evaluates both architectures across five seeds, up to 30
epochs per selected training phase, and eight pruning iterations:

```powershell
python code/run_lottery_reproduction.py
```

The full experiment is substantially more expensive on CPU than the smoke
run. Use `--arch`, `--seeds`, `--max-epochs`, `--iterations`, `--data-dir`, and
`--output-dir` to make an explicit smaller or larger run. Results include
per-run masks/models and JSON/CSV summaries under the chosen output directory;
these generated artifacts are intentionally ignored by Git.

## Tests

Run the locked unit-test suite from the repository root:

```powershell
python -m unittest discover -s code/tests -v
```

The tests use small synthetic fixtures where possible, so they do not require
an MNIST download. They cover data splitting, model construction, pruning and
rewinding, statistics, artifact I/O, training, the locked-test protocol, and
CLI parsing.

## Current limitations

- The experiment is limited to MNIST and two small architectures; results do
  not establish that LTH holds for larger models or other datasets.
- Full training is CPU-intensive and depends on the installed PyTorch and
  torchvision versions, hardware, and random seeds.
- The validation split is fixed per seed, while the test set is only an
  end-of-run evaluation; this is a reproduction protocol, not a deployment
  benchmark.
- Downloaded data and generated checkpoints/results are local run artifacts,
  not versioned evidence supplied by this repository.

## Repository layout

```text
code/
  run_lottery_reproduction.py  # public CLI
  lottery/                     # compact experiment package
  tests/                       # unit tests
requirements.txt               # NumPy, PyTorch, torchvision
```
