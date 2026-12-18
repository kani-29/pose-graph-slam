
import numpy as np
from scipy.spatial import cKDTree


def find_correspondences(
    source: np.ndarray,
    target: np.ndarray,
    max_distance: float = 1.0,
    tree: cKDTree | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    src = np.asarray(source, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("source must have shape (N, 2)")

    if tgt.ndim != 2 or tgt.shape[1] != 2:
        raise ValueError("target must have shape (M, 2)")

    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max_distance must be positive and finite")

    if len(src) == 0 or len(tgt) == 0:
        raise ValueError("Point clouds must not be empty")

    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(tgt)):
        raise ValueError("Point clouds must contain finite values")

    kd_tree = cKDTree(tgt) if tree is None else tree

    if kd_tree.n != len(tgt):
        raise ValueError("KD-tree size does not match target")

    dists, indices = kd_tree.query(
        src,
        k=1,
        distance_upper_bound=max_distance,
    )

    valid = np.isfinite(dists) & (indices < len(tgt))

    return (
        src[valid],
        tgt[indices[valid]],
        dists[valid],
    )
