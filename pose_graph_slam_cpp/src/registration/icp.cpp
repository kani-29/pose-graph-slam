
#include "pose_graph_slam_cpp/registration/icp.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/SVD>
#include <Eigen/LU>
#include <utility>
#include <algorithm>
#include "pose_graph_slam_cpp/registration/correspondence_search.hpp"
#include "pose_graph_slam_cpp/registration/robust_correspondence.hpp"
namespace pose_graph_slam_cpp
{
namespace
{

Pose2D estimate_rigid_transform(
    const PointCloud2D& source,
    const PointCloud2D& target,
    const Correspondences& correspondences)
{
    Point2D source_centroid = Point2D::Zero();
    Point2D target_centroid = Point2D::Zero();

    for (const auto& correspondence : correspondences)
    {
        source_centroid += source[correspondence.source_index];
        target_centroid += target[correspondence.target_index];
    }

    const double count =
        static_cast<double>(correspondences.size());

    source_centroid /= count;
    target_centroid /= count;

    Eigen::Matrix2d covariance = Eigen::Matrix2d::Zero();

    for (const auto& correspondence : correspondences)
    {
        const Point2D p =
            source[correspondence.source_index] - source_centroid;

        const Point2D q =
            target[correspondence.target_index] - target_centroid;

        covariance += p * q.transpose();
    }

    Eigen::JacobiSVD<Eigen::Matrix2d> svd(
        covariance,
        Eigen::ComputeFullU | Eigen::ComputeFullV);

    const Eigen::Matrix2d U = svd.matrixU();
    const Eigen::Matrix2d V = svd.matrixV();

    Eigen::Matrix2d correction = Eigen::Matrix2d::Identity();

    if ((V * U.transpose()).determinant() < 0.0)
    {
        correction(1, 1) = -1.0;
    }

    const Eigen::Matrix2d rotation =
        V * correction * U.transpose();

    const Point2D translation =
        target_centroid - rotation * source_centroid;

    const double angle =
        std::atan2(rotation(1, 0), rotation(0, 0));

    return Pose2D(
        translation.x(),
        translation.y(),
        angle);
}

void transform_cloud(
    PointCloud2D& cloud,
    const Pose2D& transform)
{
    for (auto& point : cloud)
    {
        point = transform.transform_point(point);
    }
}

double calculate_rmse(
    const PointCloud2D& source,
    const PointCloud2D& target,
    const Correspondences& correspondences)
{
    double squared_error = 0.0;

    for (const auto& correspondence : correspondences)
    {
        const Point2D error =
            source[correspondence.source_index] -
            target[correspondence.target_index];

        squared_error += error.squaredNorm();
    }

    return std::sqrt(
        squared_error /
        static_cast<double>(correspondences.size()));
}

}  // namespace

ICP::ICP(const ICPOptions& options)
    : options_(options)
{
    if (options_.max_iterations == 0)
    {
        throw std::invalid_argument(
            "ICP maximum iterations must be positive");
    }

    if (options_.max_correspondence_distance <= 0.0 ||
        !std::isfinite(options_.max_correspondence_distance))
    {
        throw std::invalid_argument(
            "ICP correspondence distance must be positive");
    }

    if (options_.transformation_epsilon < 0.0 ||
        options_.fitness_epsilon < 0.0)
    {
        throw std::invalid_argument(
            "ICP convergence thresholds cannot be negative");
    }

    if (options_.min_correspondences < 3)
    {
        throw std::invalid_argument(
            "ICP requires at least three correspondences");
    }

    if (options_.correspondence_ratio <= 0.0 ||
        options_.correspondence_ratio > 1.0)
    {
        throw std::invalid_argument(
            "ICP correspondence ratio must be in (0, 1]");
    }
}

ICPResult ICP::align(
    const PointCloud2D& source,
    const PointCloud2D& target) const
{
    ICPResult result;

    if (source.size() < options_.min_correspondences ||
        target.size() < options_.min_correspondences)
    {
        return result;
    }

    PointCloud2D current = source;
    Pose2D total_transform;

    double previous_rmse =
        std::numeric_limits<double>::infinity();

    for (std::size_t iteration = 0;
         iteration < options_.max_iterations;
         ++iteration)
    {
        Correspondences correspondences;

        if (options_.use_reciprocal_correspondences)
        {
            correspondences = find_reciprocal_correspondences(
                current,
                target,
                options_.max_correspondence_distance);
        }
        else
        {
            correspondences = find_correspondences(
                current,
                target,
                options_.max_correspondence_distance);
        }

        correspondences = trim_correspondences(
            std::move(correspondences),
            options_.correspondence_ratio);

        if (correspondences.size() < options_.min_correspondences)
        {
            return result;
        }

        const Pose2D delta = estimate_rigid_transform(
            current,
            target,
            correspondences);

        transform_cloud(current, delta);

        // Each new correction is expressed in the target frame,
        // so compose it on the left.
        total_transform = delta * total_transform;

        const double rmse = calculate_rmse(
            current,
            target,
            correspondences);

        const double translation_change =
            std::hypot(delta.x, delta.y);

        const double rotation_change =
            std::abs(delta.theta);

        const double fitness_change =
            std::abs(previous_rmse - rmse);

        result.success = true;
        result.transform = total_transform;
        result.iterations = iteration + 1;
        result.num_correspondences = correspondences.size();
        result.rmse = rmse;

        if (translation_change < options_.transformation_epsilon &&
            rotation_change < options_.transformation_epsilon)
        {
            result.converged = true;
            break;
        }

        if (std::isfinite(previous_rmse) &&
            fitness_change < options_.fitness_epsilon)
        {
            result.converged = true;
            break;
        }

        previous_rmse = rmse;
    }

    return result;
}

}  // namespace pose_graph_slam_cpp
