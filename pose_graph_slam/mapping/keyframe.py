
from dataclasses import dataclass
import numpy as np


@dataclass
class Keyframe:
    id: int
    timestamp: float
    pose: np.ndarray
    scan: np.ndarray

    def __post_init__(self):
        self.pose = np.asarray(self.pose, dtype=np.float64).copy()
        self.scan = np.asarray(self.scan, dtype=np.float64).copy()

        if self.pose.shape != (3, 3):
            raise ValueError("pose must have shape (3, 3)")

        if not np.all(np.isfinite(self.pose)):
            raise ValueError("pose must contain finite values")

        if self.scan.ndim != 2 or self.scan.shape[1] != 2:
            raise ValueError("scan must have shape (N, 2)")

        if not np.all(np.isfinite(self.scan)):
            raise ValueError("scan must contain finite values")

        if not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")

        if self.id < 0:
            raise ValueError("keyframe id must be non-negative")
