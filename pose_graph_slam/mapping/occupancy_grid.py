
import numpy as np


class OccupancyGridMapper:

    def __init__(
        self,
        width: int = 400,
        height: int = 400,
        resolution: float = 0.05,
        origin_x: float = -10.0,
        origin_y: float = -10.0,
        free_update: float = -0.35,
        occupied_update: float = 0.85,
        min_log_odds: float = -5.0,
        max_log_odds: float = 5.0,
    ):

        if width <= 0 or height <= 0:
            raise ValueError("Grid dimensions must be positive")

        if resolution <= 0:
            raise ValueError("Resolution must be positive")

        if free_update >= 0:
            raise ValueError("free_update must be negative")

        if occupied_update <= 0:
            raise ValueError("occupied_update must be positive")

        if min_log_odds >= max_log_odds:
            raise ValueError("Invalid log-odds limits")

        self.width = width
        self.height = height
        self.resolution = resolution

        self.origin_x = origin_x
        self.origin_y = origin_y

        self.free_update = free_update
        self.occupied_update = occupied_update

        self.min_log_odds = min_log_odds
        self.max_log_odds = max_log_odds

        # Grid convention: grid[y, x].
        # Zero means unknown.
        self.log_odds = np.zeros(
            (height, width),
            dtype=np.float64,
        )

    def world_to_grid(self, point: np.ndarray):
        """Convert a world-frame point into grid coordinates."""

        x = int(np.floor(
            (point[0] - self.origin_x) / self.resolution
        ))

        y = int(np.floor(
            (point[1] - self.origin_y) / self.resolution
        ))

        return x, y

    def is_inside(self, x: int, y: int) -> bool:
        return (
            0 <= x < self.width
            and 0 <= y < self.height
        )

    @staticmethod
    def bresenham(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
    ) -> list[tuple[int, int]]:
        """Return integer grid cells along a line."""

        cells = []

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)

        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1

        error = dx - dy

        while True:
            cells.append((x0, y0))

            if x0 == x1 and y0 == y1:
                break

            error2 = 2 * error

            if error2 > -dy:
                error -= dy
                x0 += sx

            if error2 < dx:
                error += dx
                y0 += sy

        return cells

    def update_ray(
        self,
        robot_position: np.ndarray,
        endpoint: np.ndarray,
    ):
        """Update free and occupied cells for one LiDAR ray."""

        start = self.world_to_grid(robot_position)
        end = self.world_to_grid(endpoint)

        x0, y0 = start
        x1, y1 = end

        if not self.is_inside(x0, y0):
            return

        cells = self.bresenham(x0, y0, x1, y1)

        # Free cells: exclude the endpoint.
        for x, y in cells[:-1]:

            if self.is_inside(x, y):
                self.log_odds[y, x] += self.free_update

        # Mark endpoint occupied only if it is inside the map.
        if self.is_inside(x1, y1):
            self.log_odds[y1, x1] += self.occupied_update

        np.clip(
            self.log_odds,
            self.min_log_odds,
            self.max_log_odds,
            out=self.log_odds,
        )

    def update(
        self,
        scan_points: np.ndarray,
        robot_pose: np.ndarray,
    ):
        """
        Integrate a scan into the map.

        scan_points: Nx2 points in robot-local coordinates.
        robot_pose: 3x3 optimized robot pose in map coordinates.
        """

        scan_points = np.asarray(scan_points, dtype=np.float64)
        robot_pose = np.asarray(robot_pose, dtype=np.float64)

        if scan_points.ndim != 2 or scan_points.shape[1] != 2:
            raise ValueError("scan_points must have shape (N, 2)")

        if not np.all(np.isfinite(scan_points)):
            raise ValueError("scan_points must be finite")

        if robot_pose.shape != (3, 3):
            raise ValueError("robot_pose must have shape (3, 3)")

        if not np.all(np.isfinite(robot_pose)):
            raise ValueError("robot_pose must be finite")

        robot_position = robot_pose[:2, 2]

        # Transform local LiDAR points into the map frame.
        world_points = (
            scan_points @ robot_pose[:2, :2].T
            + robot_position
        )

        for endpoint in world_points:
            self.update_ray(
                robot_position,
                endpoint,
            )

    def get_probability_map(self) -> np.ndarray:
        """Return occupancy probabilities in [0, 1]."""

        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def get_occupancy_grid(self) -> np.ndarray:
        """
        Return ROS-compatible occupancy values.

        Unknown = -1
        Free    = 0
        Occupied = 100
        """

        probabilities = self.get_probability_map()

        grid = np.full(
            (self.height, self.width),
            -1,
            dtype=np.int8,
        )

        known = self.log_odds != 0.0

        grid[known] = np.round(
            probabilities[known] * 100
        ).astype(np.int8)

        return grid

    def reset(self):
        self.log_odds.fill(0.0)
