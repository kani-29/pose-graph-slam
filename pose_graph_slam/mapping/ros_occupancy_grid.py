
import numpy as np

from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose


def to_ros_occupancy_grid(
    mapper,
    frame_id: str = "map",
    stamp=None,
) -> OccupancyGrid:

    msg = OccupancyGrid()

    if stamp is not None:
        msg.header.stamp = stamp

    msg.header.frame_id = frame_id

    msg.info.resolution = float(mapper.resolution)
    msg.info.width = int(mapper.width)
    msg.info.height = int(mapper.height)

    # Map origin is the bottom-left corner.
    msg.info.origin.position.x = float(mapper.origin_x)
    msg.info.origin.position.y = float(mapper.origin_y)
    msg.info.origin.position.z = 0.0

    msg.info.origin.orientation.x = 0.0
    msg.info.origin.orientation.y = 0.0
    msg.info.origin.orientation.z = 0.0
    msg.info.origin.orientation.w = 1.0

    grid = mapper.get_occupancy_grid()

    # ROS OccupancyGrid uses row-major order:
    # x changes fastest, then y.
    msg.data = grid.flatten(order="C").tolist()

    return msg
