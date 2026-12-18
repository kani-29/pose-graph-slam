
#pragma once

#include <cmath>
#include <stdexcept>

#include <Eigen/Core>

#include "pose_graph_slam_cpp/core/pose2d.hpp"

namespace pose_graph_slam_cpp
{

using Vector3 = Eigen::Vector3d;

class SE2
{
public:

    // Exponential map: R^3 -> SE(2)
    static Pose2D exp(const Vector3& xi)
    {
        const double rho_x = xi(0);
        const double rho_y = xi(1);
        const double phi = xi(2);

        double A;
        double B;

        if (std::abs(phi) < 1e-8)
        {
            A = 1.0 - phi * phi / 6.0;
            B = phi / 2.0;
        }
        else
        {
            A = std::sin(phi) / phi;
            B = (1.0 - std::cos(phi)) / phi;
        }

        const double tx = A * rho_x - B * rho_y;
        const double ty = B * rho_x + A * rho_y;

        return Pose2D(tx, ty, phi);
    }

    // Logarithm map: SE(2) -> R^3
    static Vector3 log(const Pose2D& pose)
    {
        const double phi = pose.theta;

        double A;
        double B;

        if (std::abs(phi) < 1e-8)
        {
            A = 1.0 - phi * phi / 6.0;
            B = phi / 2.0;
        }
        else
        {
            A = std::sin(phi) / phi;
            B = (1.0 - std::cos(phi)) / phi;
        }

        const double determinant = A * A + B * B;

        if (determinant < 1e-15)
        {
            throw std::runtime_error(
                "SE2 logarithm is numerically singular"
            );
        }

        const double rho_x =
            (A * pose.x + B * pose.y) / determinant;

        const double rho_y =
            (-B * pose.x + A * pose.y) / determinant;

        return Vector3(rho_x, rho_y, phi);
    }
};

}  // namespace pose_graph_slam_cpp
