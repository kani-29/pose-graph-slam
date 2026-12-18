
import numpy as np

from .geometry import validate_se2
from ..core.lie import SE2Lie


class PoseEdge:

    def __init__(
        self,
        from_id: int,
        to_id: int,
        measurement: np.ndarray,
        information: np.ndarray,
        edge_type: str = "odometry",
    ):
        if from_id == to_id:
            raise ValueError("An edge must connect two different vertices")

        if from_id < 0 or to_id < 0:
            raise ValueError("Vertex IDs must be non-negative")

        self.from_id = int(from_id)
        self.to_id = int(to_id)

        # Z_ij: transformation from frame j into frame i.
        self.measurement = validate_se2(
            measurement,
            "edge measurement",
        )

        information = np.asarray(information, dtype=np.float64)

        if information.shape != (3, 3):
            raise ValueError("Information matrix must have shape (3, 3)")

        if not np.all(np.isfinite(information)):
            raise ValueError("Information matrix must be finite")

        if not np.allclose(information, information.T, atol=1e-8):
            raise ValueError("Information matrix must be symmetric")

        if np.min(np.linalg.eigvalsh(information)) <= 0.0:
            raise ValueError("Information matrix must be positive definite")

        self.information = information.copy()
        self.edge_type = str(edge_type)

    def residual(
        self,
        pose_i: np.ndarray,
        pose_j: np.ndarray,
    ) -> np.ndarray:
        """
        Compute Log(Z_ij^-1 * (T_i^-1 * T_j)).

        pose_i and pose_j are world-from-body transformations.
        """
        pose_i = validate_se2(pose_i, "pose_i")
        pose_j = validate_se2(pose_j, "pose_j")

        predicted = np.linalg.inv(pose_i) @ pose_j

        error_transform = (
            np.linalg.inv(self.measurement) @ predicted
        )

        return SE2Lie.log(error_transform)

    def chi_squared_error(
        self,
        pose_i: np.ndarray,
        pose_j: np.ndarray,
    ) -> float:
        """Return the weighted squared residual."""
        r = self.residual(pose_i, pose_j)

        return float(r.T @ self.information @ r)
