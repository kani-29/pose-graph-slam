
#pragma once

#include <cstddef>

#include "pose_graph_slam_cpp/core/pose2d.hpp"

namespace pose_graph_slam_cpp
{

struct Vertex
{
    std::size_t id{0};
    Pose2D pose;
    bool fixed{false};
};

}  // namespace pose_graph_slam_cpp
