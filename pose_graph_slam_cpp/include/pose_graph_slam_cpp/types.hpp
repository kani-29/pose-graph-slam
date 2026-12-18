#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

namespace pose_graph_slam_cpp
{

constexpr double PI=3.1415926;

// 2D point 
struct Point2
{
    double x;
    double y;
};

struct Pose2
{
    double x;
    double y;
    double theta;

    Eigen::Matrix3d matrix() const 
    {
        const double c=std::cos(theta);
        const double s=std::sin(theta);

        Eigen::Matrix3d T=Eigen::Matrix3d::Identity();

        T(0,0)=c;
        T(0,1)=-s;
        T(1,0)=s;
        T(1,1)=c;

        T(0,2)=x;
        T(1,2)=y;

        return T;

    }


    static Pose2 fromMatrix(const Eigen::Matrix3d &T)
    {
        Pose2 pose;

        pose.x=T(0,2);
        pose.y=T(1,2);
        pose.theta=std::atan2(T(1,0),T(0,0));

        return pose;
    }

};

// Normalize angle to [-PI, PI]
inline double normalizeAngle(double angle)
{
    return std::atan2(std::sin(angle), std::cos(angle));
}

// Compose two poses: T_ac = T_ab * T_bc
inline Pose2 compose(const Pose2 &a, const Pose2 &b)
{
    return Pose2::fromMatrix(a.matrix() * b.matrix());
}

// Inverse transformation
inline Pose2 inverse(const Pose2 &pose)
{
    return Pose2::fromMatrix(pose.matrix().inverse());
}

// Relative transformation: T_ab = inverse(T_a) * T_b
inline Pose2 between(const Pose2 &a, const Pose2 &b)
{
    return compose(inverse(a), b);
}

} // namespace pose_graph_slam_cpp

