import numpy as np


def delivery_score(status):
    return {
        "success": 1.0,
        "overshoot": 0.7,
        "crash": 0.0,
        "out_of_bounds": 0.0,
        "timeout": 0.0,
    }[status]


def load_ood_grid(path):
    grid = np.load(path, allow_pickle=False)
    if grid.shape != (10, 10) or grid.dtype.kind not in "fiu":
        raise ValueError(f"Expected a 10x10 numeric WSR grid in {path}")
    if not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
        raise ValueError(f"Expected finite WSR fractions in [0, 1] in {path}")
    return grid


def read_metrics(path):
    record = np.load(path, allow_pickle=True).item()
    statuses = record["status"]
    scores = np.array([delivery_score(status) for status in statuses])
    if not scores.size or not np.array_equal(scores, record["success"]):
        raise ValueError(f"Inconsistent delivery scores in {path}")
    return record
