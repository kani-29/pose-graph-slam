
import numpy as np

from ..mapping.keyframe import Keyframe


class LoopClosureDetector:
    """
    Detect potential loop-closure candidates using spatial proximity.

    This class only identifies candidates. It does not confirm
    that two scans represent the same physical location.
    """

    def __init__(
        self,
        search_radius: float = 2.0,
        min_id_separation: int = 20,
        max_candidates: int = 5,
    ):
        if search_radius <= 0.0:
            raise ValueError("search_radius must be positive")

        if min_id_separation < 1:
            raise ValueError("min_id_separation must be positive")

        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")

        self.search_radius = search_radius
        self.min_id_separation = min_id_separation
        self.max_candidates = max_candidates

    @staticmethod
    def _position(keyframe: Keyframe) -> np.ndarray:
        """Extract the x, y position from a keyframe pose."""
        return np.asarray(
            keyframe.pose[:2, 2],
            dtype=np.float64,
        )

    def detect_candidates(
        self,
        current: Keyframe,
        keyframes: list[Keyframe],
    ) -> list[Keyframe]:
        """
        Find historical keyframes close to the current keyframe.

        Args:
            current: Current keyframe.
            keyframes: Previously stored keyframes.

        Returns:
            Candidate keyframes ordered by increasing distance.
        """
        current_position = self._position(current)

        candidates = []

        for keyframe in keyframes:
            # Exclude the current keyframe.
            if keyframe.id == current.id:
                continue

            # Exclude temporally nearby keyframes.
            if abs(current.id - keyframe.id) < self.min_id_separation:
                continue

            candidate_position = self._position(keyframe)

            distance = float(
                np.linalg.norm(
                    current_position - candidate_position
                )
            )

            if distance <= self.search_radius:
                candidates.append((distance, keyframe))

        # Closest spatial candidates first.
        candidates.sort(key=lambda item: item[0])

        return [
            keyframe
            for _, keyframe in candidates[:self.max_candidates]
        ]
