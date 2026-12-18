
#pragma once

#include <cstddef>
#include <vector>

namespace pose_graph_slam_cpp
{

struct Correspondence
{
    std::size_t source_index;
    std::size_t target_index;
    double squared_distance;
};

using Correspondences = std::vector<Correspondence>;

}  // namespace pose_graph_slam_cpp
