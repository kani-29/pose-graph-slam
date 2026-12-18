
import numpy as np

from pose_graph_slam.core.se2 import SE2
from .keyframe import Keyframe


def wrap_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


class KeyframeManager:

    def __init__(
        self,
        translation_threshold: float = 0.3,
        rotation_threshold: float = np.deg2rad(10.0),
        time_threshold: float = 2.0,
    ):

        if not np.isfinite(translation_threshold) or translation_threshold <= 0:
            raise ValueError("translation_threshold must be positive")

        if not np.isfinite(rotation_threshold) or rotation_threshold <= 0:
            raise ValueError("rotation_threshold must be positive")

        if not np.isfinite(time_threshold) or time_threshold <= 0:
            raise ValueError("time_threshold must be positive")

        self.translation_threshold = translation_threshold
        self.rotation_threshold = rotation_threshold
        self.time_threshold = time_threshold

        self.keyframes: list[Keyframe] = []

    def should_create_keyframe(
        self,
        current_pose: np.ndarray,
        timestamp: float,
    ) -> bool:

        if not self.keyframes:
            return True

        previous = self.keyframes[-1]

        relative = SE2.between(
            previous.pose,
            current_pose,
        )

        relative_pose = SE2.to_pose(relative)

        translation = np.hypot(
            relative_pose.x,
            relative_pose.y,
        )

        rotation = abs(wrap_angle(relative_pose.theta))

        elapsed_time = timestamp - previous.timestamp

        return (
            translation >= self.translation_threshold
            or rotation >= self.rotation_threshold
            or elapsed_time >= self.time_threshold
        )

    def add_keyframe(
        self,
        pose: np.ndarray,
        scan: np.ndarray,
        timestamp: float,
    ) -> Keyframe:

        pose = np.asarray(pose, dtype=np.float64)

        if pose.shape != (3, 3) or not np.all(np.isfinite(pose)):
            raise ValueError("pose must be a finite 3x3 matrix")

        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")

        if self.keyframes and timestamp < self.keyframes[-1].timestamp:
            raise ValueError("Keyframe timestamps must be non-decreasing")

        keyframe = Keyframe(
            id=len(self.keyframes),
            timestamp=timestamp,
            pose=pose,
            scan=scan,
        )

        self.keyframes.append(keyframe)

        return keyframe

    def process(
        self,
        pose: np.ndarray,
        scan: np.ndarray,
        timestamp: float,
    ) -> tuple[bool, Keyframe | None]:

        if not self.keyframes:
            return True, self.add_keyframe(pose, scan, timestamp)

        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")

        if timestamp < self.keyframes[-1].timestamp:
            raise ValueError("Timestamp cannot move backwards")

        if not self.should_create_keyframe(pose, timestamp):
            return False, None

        keyframe = self.add_keyframe(
            pose=pose,
            scan=scan,
            timestamp=timestamp,
        )

        return True, keyframe

    def get_last_keyframe(self) -> Keyframe | None:
        if not self.keyframes:
            return None

        return self.keyframes[-1]

    def get_relative_transform(
        self,
        previous_id: int,
        current_id: int,
    ) -> np.ndarray:

        if previous_id < 0 or current_id < 0:
            raise ValueError("Keyframe IDs must be non-negative")

        if previous_id >= len(self.keyframes):
            raise IndexError("Previous keyframe does not exist")

        if current_id >= len(self.keyframes):
            raise IndexError("Current keyframe does not exist")

        return SE2.between(
            self.keyframes[previous_id].pose,
            self.keyframes[current_id].pose,
        )
