
#pragma once

#include <vector>

#include <Eigen/Core>

namespace pose_graph_slam_cpp
{

using Point2D = Eigen::Vector2d;
using PointCloud2D = std::vector<Point2D>;

struct LaserScan2D
{
    PointCloud2D points;

    double angle_min{0.0};
    double angle_max{0.0};
    double angle_increment{0.0};

    double range_min{0.0};
    double range_max{0.0};

    std::size_t original_size{0};

    std::size_t size() const
    {
        return points.size();
    }

    bool empty() const
    {
        return points.empty();
    }
};

}  // namespace pose_graph_slam_cpp
