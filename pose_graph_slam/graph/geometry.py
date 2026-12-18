
import numpy as np


def validate_se2(matrix: np.ndarray, name: str = "pose") -> np.ndarray:
    """Validate and return a copied 3x3 SE(2) transformation."""
    matrix = np.asarray(matrix, dtype=np.float64)

    if matrix.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3)")

    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")

    if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError(f"{name} has an invalid homogeneous bottom row")

    rotation = matrix[:2, :2]

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(2),
        atol=1e-6,
    ):
        raise ValueError(f"{name} rotation matrix is not orthogonal")

    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError(f"{name} rotation determinant must be +1")

    return matrix.copy()
