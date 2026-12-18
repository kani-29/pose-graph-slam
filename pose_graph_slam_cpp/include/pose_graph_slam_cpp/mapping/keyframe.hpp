
#pragma once

#include <cstddef>

#include "pose_graph_slam_cpp/core/pose2d.hpp"
#include "pose_graph_slam_cpp/sensors/lidar.hpp"

namespace pose_graph_slam_cpp
{

struct Keyframe
{
    std::size_t id{0};

    // Estimated robot pose in the world frame.
    Pose2D pose;

    // LiDAR scan captured at this pose.
    PointCloud2D scan;

    // Scan timestamp in seconds.
    double timestamp{0.0};

    // Relative pose from the previous keyframe.
    // Identity for the first keyframe.
    Pose2D relative_pose;
};

}  // namespace pose_graph_slam_cpp
