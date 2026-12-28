import numpy as np


def load_ood_grid(path):
    grid = np.load(path, allow_pickle=False)
    if grid.shape != (10, 10) or grid.dtype.kind not in "fiu":
        raise ValueError(f"Expected a 10x10 numeric WSR grid in {path}")
    if not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
        raise ValueError(f"Expected finite WSR fractions in [0, 1] in {path}")
    return grid
