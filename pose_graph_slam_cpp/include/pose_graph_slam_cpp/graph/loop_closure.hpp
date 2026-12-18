
#pragma once

#include <cstddef>
#include <vector>

#include "pose_graph_slam_cpp/graph/pose_graph.hpp"
#include "pose_graph_slam_cpp/mapping/keyframe.hpp"
#include "pose_graph_slam_cpp/registration/icp.hpp"

namespace pose_graph_slam_cpp
{

struct LoopClosureOptions
{
    double search_radius{2.0};
    std::size_t min_keyframe_separation{10};
    double max_icp_rmse{0.15};
    double max_correspondence_distance{0.5};
    std::size_t min_correspondences{20};
};

class LoopClosureDetector
{
public:
    explicit LoopClosureDetector(
        const LoopClosureOptions& options = LoopClosureOptions{});

    bool detect_and_add(
        const Keyframe& current,
        const std::vector<Keyframe>& previous_keyframes,
        PoseGraph& graph) const;

private:
    LoopClosureOptions options_;
    ICP icp_;
};

}  // namespace pose_graph_slam_cpp
