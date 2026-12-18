
import numpy as np
from scipy.spatial import cKDTree
from .nearest_neighbor import find_correspondences
from .rigid_transform import estimate_rigid_transform


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply an SE(2) transformation to an Nx2 point cloud."""

    return points @ T[:2, :2].T + T[:2, 2]


def point_to_point_icp(
    source: np.ndarray,
    target: np.ndarray,
    initial_guess: np.ndarray | None = None,
    max_iterations: int = 50,
    max_correspondence_distance: float = 1.0,
    tolerance: float = 1e-6,
    min_correspondences: int = 10,
):
    """
    Point-to-point ICP.

    Aligns source to target.

    Returns:
        T: Estimated transformation from source to target.
        converged: Whether the convergence criterion was reached.
        rmse: Final correspondence RMSE.
    """

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source must have shape (N, 2)")

    if target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("target must have shape (N, 2)")

    if len(source) < min_correspondences:
        raise ValueError("Insufficient source points")

    if len(target) < min_correspondences:
        raise ValueError("Insufficient target points")

    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("Point clouds must contain finite values")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    if min_correspondences < 2:
        raise ValueError("min_correspondences must be at least 2")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")

    # Initial transformation.
    if initial_guess is None:
        T = np.eye(3, dtype=np.float64)
    else:
        T = np.asarray(initial_guess, dtype=np.float64).copy()

        if T.shape != (3, 3) or not np.all(np.isfinite(T)):
            raise ValueError("initial_guess must be a finite 3x3 matrix")

    converged = False
    previous_rmse = np.inf

    target_tree = cKDTree(target)

    for iteration in range(max_iterations):

        transformed = transform_points(T, source)

        src_corr, tgt_corr, distances = find_correspondences(
            transformed,
            target,
            max_distance=max_correspondence_distance,
            tree=target_tree,
        )

        if len(src_corr) < min_correspondences:
            break

        # Estimate incremental transformation.
        delta_T = estimate_rigid_transform(
            src_corr,
            tgt_corr,
        )

        # Update the total transformation.
        T = delta_T @ T

        # Calculate alignment error.
        updated_source = transform_points(T, source)

        _, _, updated_distances = find_correspondences(
            updated_source,
            target,
            max_distance=max_correspondence_distance,
        )

        if len(updated_distances) < min_correspondences:
            break

        rmse = np.sqrt(np.mean(updated_distances ** 2))

        if abs(previous_rmse - rmse) < tolerance:
            converged = True
            previous_rmse = rmse
            break

        previous_rmse = rmse

    return T, converged, previous_rmse
