
import numpy as np


def laser_scan_to_points(
    ranges,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    max_range: float | None = None,
) -> np.ndarray:
    """
    Convert LaserScan polar measurements into an Nx2 Cartesian point cloud.

    Invalid measurements (NaN, Inf, zero, and out-of-range values)
    are discarded.

    Returns:
        points: NumPy array with shape (N, 2).
    """

    ranges = np.asarray(ranges, dtype=np.float64)

    if ranges.ndim != 1:
        raise ValueError("ranges must be a 1D array")

    if not np.isfinite(angle_min):
        raise ValueError("angle_min must be finite")

    if not np.isfinite(angle_increment):
        raise ValueError("angle_increment must be finite")

    if not np.isfinite(range_min) or not np.isfinite(range_max):
        raise ValueError("range limits must be finite")

    if range_min < 0 or range_max <= range_min:
        raise ValueError("Invalid range limits")

    if max_range is not None:
        if not np.isfinite(max_range) or max_range <= 0:
            raise ValueError("max_range must be positive and finite")

        effective_max = min(range_max, max_range)
    else:
        effective_max = range_max

    # Generate the angle corresponding to each beam.
    indices = np.arange(len(ranges), dtype=np.float64)
    angles = angle_min + indices * angle_increment

    # Keep only valid measurements.
    valid = (
        np.isfinite(ranges)
        & (ranges >= range_min)
        & (ranges <= effective_max)
    )

    valid_ranges = ranges[valid]
    valid_angles = angles[valid]

    # Polar to Cartesian conversion.
    x = valid_ranges * np.cos(valid_angles)
    y = valid_ranges * np.sin(valid_angles)

    return np.column_stack((x, y))


def laser_scan_msg_to_points(msg, max_range=None) -> np.ndarray:
    """
    Convert a ROS LaserScan message into an Nx2 point cloud.

    Uses duck typing so this function can also be tested without
    importing ROS message packages.
    """

    return laser_scan_to_points(
        ranges=msg.ranges,
        angle_min=msg.angle_min,
        angle_increment=msg.angle_increment,
        range_min=msg.range_min,
        range_max=msg.range_max,
        max_range=max_range,
    )


def voxel_downsample(
    points: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    """
    Downsample a 2D point cloud using voxel-grid filtering.

    Each occupied voxel is represented by the centroid of its points.

    Args:
        points: Nx2 Cartesian point cloud.
        voxel_size: Width of each square voxel in metres.

    Returns:
        Downsampled Mx2 point cloud.
    """

    points = np.asarray(points, dtype=np.float64)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")

    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("voxel_size must be positive and finite")

    # Remove invalid points.
    points = points[np.all(np.isfinite(points), axis=1)]

    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float64)

    # Calculate integer voxel coordinates.
    voxel_indices = np.floor(points / voxel_size).astype(np.int64)

    # Find unique voxels and assign every point to a voxel.
    unique_voxels, inverse = np.unique(
        voxel_indices,
        axis=0,
        return_inverse=True,
    )

    # Accumulate point coordinates per voxel.
    sums = np.zeros((len(unique_voxels), 2), dtype=np.float64)
    counts = np.zeros(len(unique_voxels), dtype=np.int64)

    np.add.at(sums, inverse, points)
    np.add.at(counts, inverse, 1)

    # Compute voxel centroids.
    return sums / counts[:, None]
