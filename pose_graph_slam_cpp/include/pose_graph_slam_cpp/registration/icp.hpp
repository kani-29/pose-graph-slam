
#pragma once

#include <cstddef>
#include <limits>

#include "pose_graph_slam_cpp/core/pose2d.hpp"
#include "pose_graph_slam_cpp/sensors/lidar.hpp"

namespace pose_graph_slam_cpp
{

struct ICPOptions
{
    std::size_t max_iterations{50};
    double max_correspondence_distance{1.0};
    double transformation_epsilon{1e-6};
    double fitness_epsilon{1e-8};
    std::size_t min_correspondences{3};

    // Keep only mutually nearest-neighbour matches.
    bool use_reciprocal_correspondences{true};

    // Keep this fraction of the closest correspondences.
    double correspondence_ratio{0.8};
};

struct ICPResult
{
    Pose2D transform;
    bool success{false};
    bool converged{false};

    std::size_t iterations{0};
    std::size_t num_correspondences{0};

    double rmse{std::numeric_limits<double>::infinity()};
};

class ICP
{
public:
    explicit ICP(const ICPOptions& options = ICPOptions{});

    ICPResult align(
        const PointCloud2D& source,
        const PointCloud2D& target) const;

private:
    ICPOptions options_;
};

}  // namespace pose_graph_slam_cpp
