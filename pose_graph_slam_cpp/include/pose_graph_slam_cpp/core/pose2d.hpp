
#pragma once

#include <cmath>
#include <Eigen/Core>

namespace pose_graph_slam_cpp
{

inline double normalize_angle(double angle)
{
    return std::atan2(std::sin(angle), std::cos(angle));
}

struct Pose2D
{
    double x{0.0};
    double y{0.0};
    double theta{0.0};

    Pose2D() = default;

    Pose2D(double x_, double y_, double theta_)
        : x(x_), y(y_), theta(normalize_angle(theta_))
    {
    }

    Eigen::Matrix2d rotation_matrix() const
    {
        const double c = std::cos(theta);
        const double s = std::sin(theta);

        Eigen::Matrix2d R;
        R << c, -s,
             s,  c;

        return R;
    }

    Eigen::Vector2d translation() const
    {
        return Eigen::Vector2d(x, y);
    }

    // Transform a point from the local frame into the world frame.
    Eigen::Vector2d transform_point(
        const Eigen::Vector2d& point) const
    {
        return rotation_matrix() * point + translation();
    }

    // Pose composition: this * other
    Pose2D operator*(const Pose2D& other) const
    {
        const Eigen::Vector2d translated =
            rotation_matrix() * other.translation()
            + translation();

        return Pose2D(
            translated.x(),
            translated.y(),
            theta + other.theta
        );
    }

    // Inverse transformation.
    Pose2D inverse() const
    {
        const Eigen::Matrix2d R_inv =
            rotation_matrix().transpose();

        const Eigen::Vector2d t_inv =
            -R_inv * translation();

        return Pose2D(
            t_inv.x(),
            t_inv.y(),
            -theta
        );
    }

    // Relative pose from this pose to another pose.
    Pose2D between(const Pose2D& other) const
    {
        return inverse() * other;
    }
};

}  // namespace pose_graph_slam_cpp
