
import numpy as np
from scipy.spatial import cKDTree


def estimate_normals(
    points: np.ndarray,
    k: int = 10,
    max_eigenvalue_ratio: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate 2D surface normals using local PCA.

    Returns:
        normals: Nx2 estimated unit normals.
        valid: N-element boolean array. False indicates an unreliable
               local line estimate.
    """

    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")

    if not np.all(np.isfinite(points)):
        raise ValueError("points must contain finite values")

    if k < 3 or k > len(points):
        raise ValueError("k must be between 3 and the number of points")

    if not 0.0 < max_eigenvalue_ratio < 1.0:
        raise ValueError("max_eigenvalue_ratio must be between 0 and 1")

    tree = cKDTree(points)

    _, indices = tree.query(points, k=k)

    normals = np.zeros_like(points)
    valid = np.zeros(len(points), dtype=bool)

    for i, neighbor_indices in enumerate(indices):

        neighbors = points[neighbor_indices]

        # Center the local neighbourhood.
        centered = neighbors - np.mean(neighbors, axis=0)

        # Local covariance matrix.
        covariance = centered.T @ centered / k

        # Eigenvalues are sorted in ascending order.
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)

        smallest = max(float(eigenvalues[0]), 0.0)
        largest = max(float(eigenvalues[1]), 0.0)

        if largest < 1e-12:
            continue

        ratio = smallest / largest

        # Reject neighbourhoods that do not resemble a line.
        if ratio > max_eigenvalue_ratio:
            continue

        normal = eigenvectors[:, 0]

        norm = np.linalg.norm(normal)

        if norm < 1e-12:
            continue

        normals[i] = normal / norm
        valid[i] = True

    return normals, valid
