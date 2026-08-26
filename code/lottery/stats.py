import numpy as np

from .config import BOOTSTRAP_N, STATS_SEED


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def bootstrap_ci(values, seed=STATS_SEED, n_boot=BOOTSTRAP_N):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    boot = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot.append(float(sample.mean()))
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def summarize_metrics(records):
    keys = [key for key in records[0] if key not in ("seed", "architecture")]
    summary = {}
    for key in keys:
        values = [record[key] for record in records]
        mean, std = mean_std(values)
        low, high = bootstrap_ci(values)
        summary[key] = {
            "mean": mean,
            "std": std,
            "ci_low": low,
            "ci_high": high,
        }
    return summary
