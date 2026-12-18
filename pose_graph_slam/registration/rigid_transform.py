
import numpy as np


def estimate_rigid_transform(
    source: np.ndarray,
    target: np.ndarray,
):
    """
    Estimate the rigid transformation aligning source to target.

    Uses the SVD-based Procrustes solution.

    Returns:
        T: 3x3 SE(2) transformation matrix.
    """

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source must have shape (N, 2)")

    if target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("target must have shape (N, 2)")

    if source.shape != target.shape:
        raise ValueError("source and target must have the same shape")

    if len(source) < 2:
        raise ValueError("At least two correspondences are required")

    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Point clouds must contain finite values")

    # Compute centroids.
    source_mean = np.mean(source, axis=0)
    target_mean = np.mean(target, axis=0)

    # Center both point clouds.
    P = source - source_mean
    Q = target - target_mean

    # Cross-covariance matrix.
    H = P.T @ Q

    # Singular value decomposition.
    U, _, Vt = np.linalg.svd(H)

    # Prevent reflection.
    V = Vt.T

    R = V @ U.T

    if np.linalg.det(R) < 0:
        V[:, -1] *= -1.0
        R = V @ U.T

    # Translation.
    t = target_mean - R @ source_mean

    # Construct SE(2) transformation.
    T = np.eye(3, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 2] = t

    return T
