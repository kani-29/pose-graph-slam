
import numpy as np
import matplotlib.pyplot as plt

from .occupancy_grid import OccupancyGridMapper


def visualize_map(
    mapper: OccupancyGridMapper,
    robot_pose: np.ndarray | None = None,
    title: str = "2D Occupancy Grid Map",
):
    grid = mapper.get_occupancy_grid()

    # Convert ROS occupancy values to display values.
    # Unknown = 0.5, free = 1.0, occupied = 0.0.
    image = np.full(grid.shape, 0.5, dtype=np.float64)

    known = grid >= 0
    image[known] = 1.0 - grid[known] / 100.0

    extent = [
        mapper.origin_x,
        mapper.origin_x + mapper.width * mapper.resolution,
        mapper.origin_y,
        mapper.origin_y + mapper.height * mapper.resolution,
    ]

    fig, ax = plt.subplots(figsize=(10, 10))

    ax.imshow(
        image,
        cmap="gray",
        origin="lower",
        extent=extent,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    if robot_pose is not None:
        x = robot_pose[0, 2]
        y = robot_pose[1, 2]
        theta = np.arctan2(
            robot_pose[1, 0],
            robot_pose[0, 0],
        )

        ax.plot(x, y, "ro", markersize=7)

        direction_length = 0.5

        ax.arrow(
            x,
            y,
            direction_length * np.cos(theta),
            direction_length * np.sin(theta),
            head_width=0.15,
            head_length=0.15,
            color="red",
        )

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.show()
