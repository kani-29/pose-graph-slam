
#pragma once

#include <algorithm>
#include <stdexcept>

#include "pose_graph_slam_cpp/registration/kdtree.hpp"
#include "pose_graph_slam_cpp/registration/correspondence.hpp"

namespace pose_graph_slam_cpp
{

inline Correspondences find_reciprocal_correspondences(
    const PointCloud2D& source,
    const PointCloud2D& target,
    double max_distance)
{
    if (max_distance <= 0.0)
    {
        throw std::invalid_argument(
            "Maximum correspondence distance must be positive");
    }

    Correspondences result;

    if (source.empty() || target.empty())
    {
        return result;
    }

    const KDTree2D source_tree(source);
    const KDTree2D target_tree(target);

    const double max_squared_distance =
        max_distance * max_distance;

    for (std::size_t i = 0; i < source.size(); ++i)
    {
        std::size_t target_index;
        double squared_distance;

        if (!target_tree.nearest_neighbor(
                source[i], target_index, squared_distance))
        {
            continue;
        }

        if (squared_distance > max_squared_distance)
        {
            continue;
        }

        std::size_t reverse_index;
        double reverse_distance;

        if (!source_tree.nearest_neighbor(
                target[target_index],
                reverse_index,
                reverse_distance))
        {
            continue;
        }

        if (reverse_index == i)
        {
            result.push_back({
                i,
                target_index,
                squared_distance
            });
        }
    }

    return result;
}

inline Correspondences trim_correspondences(
    Correspondences correspondences,
    double keep_ratio)
{
    if (keep_ratio <= 0.0 || keep_ratio > 1.0)
    {
        throw std::invalid_argument(
            "Correspondence ratio must be in (0, 1]");
    }

    if (correspondences.empty())
    {
        return correspondences;
    }

    std::sort(
        correspondences.begin(),
        correspondences.end(),
        [](const Correspondence& a, const Correspondence& b)
        {
            return a.squared_distance < b.squared_distance;
        });

    const std::size_t keep_count = std::max(
        static_cast<std::size_t>(1),
        static_cast<std::size_t>(
            std::ceil(keep_ratio * correspondences.size())));

    correspondences.resize(keep_count);

    return correspondences;
}

}  // namespace pose_graph_slam_cpp
