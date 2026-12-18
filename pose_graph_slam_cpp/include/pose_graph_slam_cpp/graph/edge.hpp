
#pragma once

#include <cstddef>

#include "pose_graph_slam_cpp/core/pose2d.hpp"

namespace pose_graph_slam_cpp
{

enum class EdgeType
{
    ODOMETRY,
    LOOP_CLOSURE
};

struct Edge
{
    std::size_t from_id{0};
    std::size_t to_id{0};

    // Measured relative transformation:
    // Z_from_to = X_from.inverse() * X_to
    Pose2D measurement;

    // Information matrix (inverse measurement covariance).
    Eigen::Matrix3d information{
        Eigen::Matrix3d::Identity()
    };

    EdgeType type{EdgeType::ODOMETRY};

    double robust_kernel_delta{1.0};
};

}  // namespace pose_graph_slam_cpp
