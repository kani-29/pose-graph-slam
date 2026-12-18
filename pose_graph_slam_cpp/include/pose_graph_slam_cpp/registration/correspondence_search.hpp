
#pragma once

#include <cmath>
#include <stdexcept>

#include "pose_graph_slam_cpp/registration/kdtree.hpp"
#include "pose_graph_slam_cpp/registration/correspondence.hpp"

namespace pose_graph_slam_cpp
{

inline Correspondences find_correspondences(
    const PointCloud2D& source,
    const PointCloud2D& target,
    double max_distance = 1.0)
{
    if (max_distance <= 0.0 || !std::isfinite(max_distance))
    {
        throw std::invalid_argument(
            "Maximum correspondence distance must be positive"
        );
    }

    Correspondences correspondences;

    if (source.empty() || target.empty())
    {
        return correspondences;
    }

    // Build the KD-tree only once for the target cloud.
    const KDTree2D tree(target);

    const double max_squared_distance =
        max_distance * max_distance;

    correspondences.reserve(source.size());

    for (std::size_t i = 0; i < source.size(); ++i)
    {
        std::size_t target_index;
        double squared_distance;

        if (!tree.nearest_neighbor(
                source[i],
                target_index,
                squared_distance))
        {
            continue;
        }

        if (squared_distance <= max_squared_distance)
        {
            correspondences.push_back({
                i,
                target_index,
                squared_distance
            });
        }
    }

    return correspondences;
}

}  // namespace pose_graph_slam_cpp
