
import rclpy

from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid

from pose_graph_slam.mapping.occupancy_grid import (
    OccupancyGridMapper,
)

from pose_graph_slam.mapping.ros_occupancy_grid import (
    to_ros_occupancy_grid,
)


class OccupancyGridNode(Node):

    def __init__(self):

        super().__init__("pose_graph_occupancy_grid")

        self.mapper = OccupancyGridMapper(
            width=400,
            height=400,
            resolution=0.05,
            origin_x=-10.0,
            origin_y=-10.0,
        )

        self.publisher = self.create_publisher(
            OccupancyGrid,
            "/map",
            10,
        )

        self.timer = self.create_timer(
            0.5,
            self.publish_map,
        )

        self.get_logger().info(
            "Occupancy grid publisher started"
        )

    def publish_map(self):

        stamp = self.get_clock().now().to_msg()

        msg = to_ros_occupancy_grid(
            self.mapper,
            frame_id="map",
            stamp=stamp,
        )

        self.publisher.publish(msg)


def main(args=None):

    rclpy.init(args=args)

    node = OccupancyGridNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
