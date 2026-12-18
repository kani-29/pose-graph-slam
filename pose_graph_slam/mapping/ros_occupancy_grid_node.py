
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid

from pose_graph_slam.core.pose2d import Pose2D
from pose_graph_slam.core.se2 import SE2

from pose_graph_slam.sensors.lidar import (
    laser_scan_msg_to_points,
)

from pose_graph_slam.mapping.occupancy_grid import (
    OccupancyGridMapper,
)

from pose_graph_slam.mapping.ros_occupancy_grid import (
    to_ros_occupancy_grid,
)


class LiveOccupancyGridNode(Node):

    def __init__(self):

        super().__init__("live_occupancy_grid")

        self.mapper = OccupancyGridMapper(
            width=400,
            height=400,
            resolution=0.05,
            origin_x=-10.0,
            origin_y=-10.0,
        )

        self.robot_pose = None
        self.last_scan_time = None

        self.scan_subscriber = self.create_subscription(
            LaserScan,
            "/scan",
            self.scan_callback,
            10,
        )

        self.odom_subscriber = self.create_subscription(
            Odometry,
            "/odom",
            self.odom_callback,
            10,
        )

        self.map_publisher = self.create_publisher(
            OccupancyGrid,
            "/map",
            10,
        )

        self.timer = self.create_timer(
            0.5,
            self.publish_map,
        )

        self.get_logger().info(
            "Live occupancy grid node started"
        )

    def odom_callback(self, msg: Odometry):

        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation

        # Extract yaw from quaternion.
        sin_yaw = 2.0 * (
            orientation.w * orientation.z
            + orientation.x * orientation.y
        )

        cos_yaw = 1.0 - 2.0 * (
            orientation.y ** 2
            + orientation.z ** 2
        )

        yaw = np.arctan2(sin_yaw, cos_yaw)

        pose = Pose2D(
            x=position.x,
            y=position.y,
            theta=yaw,
        )

        self.robot_pose = SE2.from_pose(pose)

   
    def scan_callback(self, msg: LaserScan):

        if self.robot_pose is None:
            self.get_logger().warning(
                "Waiting for odometry..."
            )
            return

        points = laser_scan_msg_to_points(msg)

        if len(points) == 0:
            self.get_logger().warning(
                "No valid LiDAR points"
            )
            return

        self.get_logger().info(
            f"LiDAR points: {len(points)}, "
            f"robot pose: "
            f"x={self.robot_pose[0, 2]:.2f}, "
            f"y={self.robot_pose[1, 2]:.2f}"
        )

        self.mapper.update(
            scan_points=points,
            robot_pose=self.robot_pose,
        )

        grid = self.mapper.get_occupancy_grid()

        known = np.count_nonzero(grid != -1)
        occupied = np.count_nonzero(grid > 50)
        free = np.count_nonzero(
            (grid >= 0) & (grid < 50)
        )

        self.get_logger().info(
            f"Map cells: known={known}, "
            f"free={free}, occupied={occupied}"
        )

        self.last_scan_time = msg.header.stamp


    def publish_map(self):

        stamp = self.get_clock().now().to_msg()

        msg = to_ros_occupancy_grid(
            self.mapper,
            frame_id="odom",
            stamp=stamp,
        )

        self.map_publisher.publish(msg)


def main(args=None):

    rclpy.init(args=args)

    node = LiveOccupancyGridNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
