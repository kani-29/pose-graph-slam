
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "pose_graph_slam_cpp/sensors/lidar.hpp"

namespace pose_graph_slam_cpp
{

class KDTree2D
{
public:
    explicit KDTree2D(const PointCloud2D& points)
        : points_(points)
    {
        std::vector<std::size_t> indices(points.size());
        std::iota(indices.begin(), indices.end(), 0);

        nodes_.reserve(points.size());
        root_ = build(indices, 0, indices.size(), 0);
    }

    bool nearest_neighbor(
        const Point2D& query,
        std::size_t& best_index,
        double& best_squared_distance) const
    {
        if (root_ < 0)
        {
            return false;
        }

        best_squared_distance =
            std::numeric_limits<double>::infinity();

        best_index = 0;

        search(
            root_,
            query,
            best_index,
            best_squared_distance
        );

        return std::isfinite(best_squared_distance);
    }

private:
    struct Node
    {
        std::size_t point_index;
        int axis;
        int left{-1};
        int right{-1};
    };

    const PointCloud2D& points_;
    std::vector<Node> nodes_;
    int root_{-1};

    int build(
        std::vector<std::size_t>& indices,
        std::size_t begin,
        std::size_t end,
        int depth)
    {
        if (begin >= end)
        {
            return -1;
        }

        const int axis = depth % 2;

        const std::size_t middle =
            begin + (end - begin) / 2;

        std::nth_element(
            indices.begin() + begin,
            indices.begin() + middle,
            indices.begin() + end,
            [&](std::size_t a, std::size_t b)
            {
                return points_[a](axis) < points_[b](axis);
            }
        );

        const int node_index =
            static_cast<int>(nodes_.size());

        nodes_.push_back({indices[middle], axis, -1, -1});

        const int left = build(
            indices, begin, middle, depth + 1
        );

        const int right = build(
            indices, middle + 1, end, depth + 1
        );

        nodes_[node_index].left = left;
        nodes_[node_index].right = right;

        return node_index;
    }

    void search(
        int node_index,
        const Point2D& query,
        std::size_t& best_index,
        double& best_squared_distance) const
    {
        if (node_index < 0)
        {
            return;
        }

        const Node& node = nodes_[node_index];
        const Point2D& point = points_[node.point_index];

        const double squared_distance =
            (query - point).squaredNorm();

        if (squared_distance < best_squared_distance)
        {
            best_squared_distance = squared_distance;
            best_index = node.point_index;
        }

        const double difference =
            query(node.axis) - point(node.axis);

        const int near_child =
            difference < 0.0 ? node.left : node.right;

        const int far_child =
            difference < 0.0 ? node.right : node.left;

        search(
            near_child,
            query,
            best_index,
            best_squared_distance
        );

        if (difference * difference < best_squared_distance)
        {
            search(
                far_child,
                query,
                best_index,
                best_squared_distance
            );
        }
    }
};

}  // namespace pose_graph_slam_cpp
