#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "geometry_msgs/msg/pose.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

#include "pose_graph_slam_cpp/graph/edge.hpp"
#include "pose_graph_slam_cpp/graph/loop_closure.hpp"
#include "pose_graph_slam_cpp/graph/optimizer.hpp"
#include "pose_graph_slam_cpp/graph/pose_graph.hpp"
#include "pose_graph_slam_cpp/mapping/keyframe_manager.hpp"
#include "pose_graph_slam_cpp/sensors/scan_processor.hpp"

namespace pose_graph_slam_cpp
{
namespace
{
constexpr unsigned int kWidth = 400;
constexpr unsigned int kHeight = 400;
constexpr double kResolution = 0.05;
constexpr double kOrigin = -10.0;

std::vector<std::pair<int, int>> ray_cells(int x0, int y0, int x1, int y1)
{
    std::vector<std::pair<int, int>> cells;
    const int dx = std::abs(x1 - x0), dy = std::abs(y1 - y0);
    const int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
    int error = dx - dy;
    while (true) {
        cells.emplace_back(x0, y0);
        if (x0 == x1 && y0 == y1) break;
        const int twice = 2 * error;
        if (twice > -dy) { error -= dy; x0 += sx; }
        if (twice < dx) { error += dx; y0 += sy; }
    }
    return cells;
}
}  // namespace

class OccupancyGridNode : public rclcpp::Node
{
public:
    OccupancyGridNode()
    : Node("pose_graph_occupancy_grid"), optimizer_()
    {
        declare_parameter<std::string>("scan_topic", "/scan");
        declare_parameter<std::string>("odom_topic", "/odom");
        declare_parameter<std::string>("map_topic", "/map");
        declare_parameter<std::string>("map_frame", "odom");
        declare_parameter<double>("keyframe_distance", 0.25);
        declare_parameter<double>("keyframe_angle", 0.20);
        auto options = KeyframeOptions{};
        options.translation_threshold = get_parameter("keyframe_distance").as_double();
        options.rotation_threshold = get_parameter("keyframe_angle").as_double();
        keyframes_ = std::make_unique<KeyframeManager>(options);

        map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>(
            get_parameter("map_topic").as_string(), rclcpp::QoS(1).transient_local());
        scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
            get_parameter("scan_topic").as_string(), rclcpp::SensorDataQoS(),
            std::bind(&OccupancyGridNode::scan_callback, this, std::placeholders::_1));
        odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
            get_parameter("odom_topic").as_string(), rclcpp::QoS(10),
            std::bind(&OccupancyGridNode::odom_callback, this, std::placeholders::_1));
        map_timer_ = create_wall_timer(std::chrono::milliseconds(500), [this]() {
            if (map_ready_) publish_map(current_stamp());
        });
        
    }

private:
    builtin_interfaces::msg::Time current_stamp() const
    {
        const int64_t nanoseconds = get_clock()->now().nanoseconds();
        builtin_interfaces::msg::Time stamp;
        stamp.sec = static_cast<int32_t>(nanoseconds / 1000000000LL);
        stamp.nanosec = static_cast<uint32_t>(nanoseconds % 1000000000LL);
        return stamp;
    }

    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
    {
        const auto &p = msg->pose.pose.position;
        const auto &q = msg->pose.pose.orientation;
        const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        latest_pose_ = Pose2D(p.x, p.y, yaw);
    }

    void scan_callback(const sensor_msgs::msg::LaserScan::SharedPtr msg)
    {
        if (!latest_pose_) return;
        const auto scan = scan_processor_.process(*msg);
        if (scan.empty() || !keyframes_->add_keyframe(
                *latest_pose_, scan.points, rclcpp::Time(msg->header.stamp).seconds())) return;

        const auto &frame = keyframes_->keyframes().back();
        const auto id = graph_.add_vertex(frame.pose);
        if (id > 0) {
            Edge odometry;
            odometry.from_id = id - 1;
            odometry.to_id = id;
            odometry.measurement = frame.relative_pose;
            odometry.information = Eigen::Vector3d(100.0, 100.0, 200.0).asDiagonal();
            graph_.add_edge(odometry);
        }
        const bool loop_added = loop_closure_.detect_and_add(
            frame, keyframes_->keyframes(), graph_);
        const auto result = optimizer_.optimize(graph_);
        if (result.success) {
            RCLCPP_DEBUG(get_logger(),
                "Graph optimized (%zu edges, loop closure %s): %.5f -> %.5f",
                graph_.edge_count(), loop_added ? "added" : "none",
                result.initial_error, result.final_error);
        }
        publish_map(msg->header.stamp);
    }

    void publish_map(const builtin_interfaces::msg::Time &stamp)
    {
        nav_msgs::msg::OccupancyGrid map;
        map.header.stamp = stamp;
        map.header.frame_id = get_parameter("map_frame").as_string();
        map.info.resolution = kResolution;
        map.info.width = kWidth;
        map.info.height = kHeight;
        map.info.origin.position.x = kOrigin;
        map.info.origin.position.y = kOrigin;
        map.info.origin.orientation.w = 1.0;
        map.data.assign(kWidth * kHeight, -1);
        std::vector<float> odds(kWidth * kHeight, 0.0F);
        const auto &frames = keyframes_->keyframes();
        for (const auto &frame : frames) {
            const auto *vertex = graph_.vertex(frame.id);
            if (!vertex) continue;
            const auto &pose = vertex->pose;
            const int sx = static_cast<int>(std::floor((pose.x - kOrigin) / kResolution));
            const int sy = static_cast<int>(std::floor((pose.y - kOrigin) / kResolution));
            for (const auto &point : frame.scan) {
                const auto world = pose.transform_point(point);
                const int ex = static_cast<int>(std::floor((world.x() - kOrigin) / kResolution));
                const int ey = static_cast<int>(std::floor((world.y() - kOrigin) / kResolution));
                for (const auto &cell : ray_cells(sx, sy, ex, ey)) {
                    const int x = cell.first, y = cell.second;
                    if (x < 0 || y < 0 || x >= static_cast<int>(kWidth) || y >= static_cast<int>(kHeight)) continue;
                    const bool endpoint = x == ex && y == ey;
                    auto &value = odds[static_cast<std::size_t>(y) * kWidth + x];
                    value = std::clamp(value + (endpoint ? 0.85F : -0.35F), -5.0F, 5.0F);
                }
            }
        }
        for (std::size_t i = 0; i < odds.size(); ++i) {
            if (odds[i] == 0.0F) continue;
            const double probability = 1.0 / (1.0 + std::exp(-odds[i]));
            map.data[i] = static_cast<int8_t>(std::lround(probability * 100.0));
        }
        map_pub_->publish(map);
        map_ready_ = true;
    }

    ScanProcessor scan_processor_;
    PoseGraph graph_;
    PoseGraphOptimizer optimizer_;
    LoopClosureDetector loop_closure_;
    std::unique_ptr<KeyframeManager> keyframes_;
    std::optional<Pose2D> latest_pose_;
    rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::TimerBase::SharedPtr map_timer_;
    bool map_ready_{false};
};
}  // namespace pose_graph_slam_cpp

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<pose_graph_slam_cpp::OccupancyGridNode>());
    rclcpp::shutdown();
    return 0;
}
