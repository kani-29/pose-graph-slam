
import numpy as np
from scipy.spatial import cKDTree

from pose_graph_slam.core.lie import SE2Lie
from .normals import estimate_normals
from .icp import transform_points


def point_to_line_icp(
    source: np.ndarray,
    target: np.ndarray,
    initial_guess: np.ndarray | None = None,
    max_iterations: int = 30,
    max_correspondence_distance: float = 1.0,
    tolerance: float = 1e-6,
    min_correspondences: int = 10,
    normal_k: int = 10,
):
    """
    Point-to-line ICP using Gauss-Newton optimization.

    Estimates a transformation mapping source onto target.

    Returns:
        T: Estimated source-to-target SE(2) transformation.
        converged: Whether the update converged.
        rmse: Final point-to-line RMSE.
    """

    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)

    if source.ndim != 2 or source.shape[1] != 2:
        raise ValueError("source must have shape (N, 2)")

    if target.ndim != 2 or target.shape[1] != 2:
        raise ValueError("target must have shape (N, 2)")

    if not np.all(np.isfinite(source)):
        raise ValueError("source contains non-finite values")

    if not np.all(np.isfinite(target)):
        raise ValueError("target contains non-finite values")

    if len(source) < min_correspondences:
        raise ValueError("Insufficient source points")

    if len(target) < normal_k:
        raise ValueError("Insufficient target points for normal estimation")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    if min_correspondences < 3:
        raise ValueError("min_correspondences must be at least 3")

    if not np.isfinite(max_correspondence_distance) or max_correspondence_distance <= 0:
        raise ValueError("max_correspondence_distance must be positive")

    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive")

    if initial_guess is None:
        T = np.eye(3, dtype=np.float64)
    else:
        T = np.asarray(initial_guess, dtype=np.float64).copy()

        if T.shape != (3, 3) or not np.all(np.isfinite(T)):
            raise ValueError("initial_guess must be a finite 3x3 matrix")

    # Target data remains fixed, so build these only once.
    target_tree = cKDTree(target)
    target_normals, normal_valid = estimate_normals(
        target,
        k=normal_k,
    )

    converged = False
    final_rmse = np.inf

    for iteration in range(max_iterations):

        # Transform source points using current estimate.
        transformed = transform_points(T, source)

        # Find nearest target points.
        distances, indices = target_tree.query(
            transformed,
            k=1,
            distance_upper_bound=max_correspondence_distance,
        )

        valid = (
            np.isfinite(distances)
            & (indices < len(target))
        )

        # Reject correspondences with unreliable normals.
        valid_indices = np.flatnonzero(valid)
        valid_indices = valid_indices[
            normal_valid[indices[valid_indices]]
        ]

        if len(valid_indices) < min_correspondences:
            break

        source_corr = transformed[valid_indices]
        target_indices = indices[valid_indices]

        target_corr = target[target_indices]
        normals = target_normals[target_indices]

        # Point-to-line residuals.
        residuals = np.sum(
            normals * (source_corr - target_corr),
            axis=1,
        )

        # Jacobian for left perturbation in SE(2).
        J = np.column_stack((
            normals[:, 0],
            normals[:, 1],
            -normals[:, 0] * source_corr[:, 1]
            + normals[:, 1] * source_corr[:, 0],
        ))

        # Solve J * delta = -residuals.
        delta, _, rank, _ = np.linalg.lstsq(
            J,
            -residuals,
            rcond=None,
        )

        # A rank-deficient system cannot constrain all 3 pose dimensions.
        if rank < 3:
            break

        # Apply the left perturbation.
        T = SE2Lie.exp(delta) @ T

        final_rmse = float(
            np.sqrt(np.mean(residuals ** 2))
        )

        if np.linalg.norm(delta) < tolerance:
            converged = True
            break

    return T, converged, final_rmse
