
import numpy as np
from scipy.spatial import cKDTree

from ..registration.point_to_line import point_to_line_icp
from ..registration.normals import estimate_normals
from ..registration.icp import transform_points


class LoopClosureVerifier:

    def __init__(
        self,
        max_correspondence_distance: float = 0.5,
        max_iterations: int = 50,
        tolerance: float = 1e-5,
        min_correspondences: int = 30,
        min_correspondence_ratio: float = 0.3,
        max_rmse: float = 0.08,
        max_translation: float = 3.0,
        max_rotation: float = np.deg2rad(45.0),
        normal_k: int = 10,
    ):

        if max_correspondence_distance <= 0:
            raise ValueError("Invalid correspondence distance")

        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")

        if min_correspondences < 3:
            raise ValueError("min_correspondences must be at least 3")

        if not 0 < min_correspondence_ratio <= 1:
            raise ValueError("Invalid correspondence ratio")

        if max_rmse <= 0:
            raise ValueError("max_rmse must be positive")

        if max_translation <= 0 or max_rotation <= 0:
            raise ValueError("Motion thresholds must be positive")

        if normal_k < 3:
            raise ValueError("normal_k must be at least 3")

        self.max_correspondence_distance = max_correspondence_distance
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.min_correspondences = min_correspondences
        self.min_correspondence_ratio = min_correspondence_ratio
        self.max_rmse = max_rmse
        self.max_translation = max_translation
        self.max_rotation = max_rotation
        self.normal_k = normal_k

    def verify(
        self,
        current_scan: np.ndarray,
        candidate_scan: np.ndarray,
        initial_guess: np.ndarray | None = None,
    ) -> dict:

        source = np.asarray(current_scan, dtype=np.float64)
        target = np.asarray(candidate_scan, dtype=np.float64)

        if source.ndim != 2 or source.shape[1] != 2:
            raise ValueError("current_scan must have shape (N, 2)")

        if target.ndim != 2 or target.shape[1] != 2:
            raise ValueError("candidate_scan must have shape (N, 2)")

        if not np.all(np.isfinite(source)):
            raise ValueError("current_scan contains non-finite values")

        if not np.all(np.isfinite(target)):
            raise ValueError("candidate_scan contains non-finite values")

        if len(source) < self.min_correspondences:
            return self._rejected("Insufficient source points")

        if len(target) < self.normal_k:
            return self._rejected("Insufficient target points")

        if initial_guess is None:
            initial_guess = np.eye(3, dtype=np.float64)

        initial_guess = np.asarray(initial_guess, dtype=np.float64)

        if initial_guess.shape != (3, 3):
            raise ValueError("initial_guess must have shape (3, 3)")

        if not np.all(np.isfinite(initial_guess)):
            raise ValueError("initial_guess contains non-finite values")

        # Run point-to-line ICP.
        T, converged, _ = point_to_line_icp(
            source=source,
            target=target,
            initial_guess=initial_guess,
            max_iterations=self.max_iterations,
            max_correspondence_distance=self.max_correspondence_distance,
            tolerance=self.tolerance,
            min_correspondences=self.min_correspondences,
            normal_k=self.normal_k,
        )

        # Recompute correspondences and residuals using the final T.
        transformed = transform_points(T, source)

        target_tree = cKDTree(target)

        distances, indices = target_tree.query(
            transformed,
            k=1,
            distance_upper_bound=self.max_correspondence_distance,
        )

        target_normals, normal_valid = estimate_normals(
            target,
            k=self.normal_k,
        )

        valid = np.isfinite(distances) & (indices < len(target))
        valid_indices = np.flatnonzero(valid)

        valid_indices = valid_indices[
            normal_valid[indices[valid_indices]]
        ]

        count = len(valid_indices)
        ratio = count / len(source)

        if count == 0:
            return self._rejected("No valid correspondences")

        source_corr = transformed[valid_indices]
        target_indices = indices[valid_indices]

        target_corr = target[target_indices]
        normals = target_normals[target_indices]

        residuals = np.sum(
            normals * (source_corr - target_corr),
            axis=1,
        )

        

        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        
        # Final point-to-line Jacobian.
        J = np.column_stack((
            normals[:, 0],
            normals[:, 1],
            -normals[:, 0] * source_corr[:, 1]
            + normals[:, 1] * source_corr[:, 0],
        ))

        # Approximate information matrix.
        variance = max(rmse ** 2, 1e-4)
        information = (J.T @ J) / variance

        # Ensure numerical symmetry and positive definiteness.
        information = 0.5 * (information + information.T)

        eigenvalues, eigenvectors = np.linalg.eigh(information)
        eigenvalues = np.clip(eigenvalues, 1e-3, 1e6)

        information = (
            eigenvectors
            @ np.diag(eigenvalues)
            @ eigenvectors.T
        )

        information = 0.5 * (information + information.T)



        translation = float(np.linalg.norm(T[:2, 2]))
        rotation = float(
            abs(np.arctan2(T[1, 0], T[0, 0]))
        )

        accepted = (
            converged
            and count >= self.min_correspondences
            and ratio >= self.min_correspondence_ratio
            and rmse <= self.max_rmse
            and translation <= self.max_translation
            and rotation <= self.max_rotation
        )

        return {
            "accepted": accepted,
            "transform": T,
            "converged": converged,
            "rmse": rmse,
            "num_correspondences": count,
            "correspondence_ratio": float(ratio),
            "information": information,
            "translation": translation,
            "rotation": rotation,
            "reason": (
                "Accepted"
                if accepted
                else "Alignment failed validation"
            ),
        }

    @staticmethod
    def _rejected(reason: str) -> dict:
        return {
            "accepted": False,
            "transform": None,
            "converged": False,
            "rmse": float("inf"),
            "num_correspondences": 0,
            "correspondence_ratio": 0.0,
            "information": None,
            "translation": 0.0,
            "rotation": 0.0,
            "reason": reason,
        }
