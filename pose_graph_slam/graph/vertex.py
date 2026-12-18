
from dataclasses import dataclass
import numpy as np

from .geometry import validate_se2


@dataclass
class PoseVertex:
    id: int
    pose: np.ndarray
    fixed: bool = False

    def __post_init__(self):
        if not isinstance(self.id, (int, np.integer)) or self.id < 0:
            raise ValueError("Vertex ID must be a non-negative integer")

        self.pose = validate_se2(self.pose, "vertex pose")
        self.fixed = bool(self.fixed)

    def set_pose(self, pose: np.ndarray) -> None:
        self.pose = validate_se2(pose, "vertex pose")
