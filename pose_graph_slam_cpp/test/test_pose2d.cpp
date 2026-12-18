
#include <gtest/gtest.h>

#include "pose_graph_slam_cpp/core/pose2d.hpp"

using pose_graph_slam_cpp::Pose2D;

TEST(Pose2DTest, IdentityPose)
{
    Pose2D pose;

    EXPECT_DOUBLE_EQ(pose.x, 0.0);
    EXPECT_DOUBLE_EQ(pose.y, 0.0);
    EXPECT_DOUBLE_EQ(pose.theta, 0.0);
}

TEST(Pose2DTest, Composition)
{
    Pose2D first(1.0, 0.0, 0.0);
    Pose2D second(1.0, 0.0, 0.0);

    Pose2D result = first * second;

    EXPECT_NEAR(result.x, 2.0, 1e-9);
    EXPECT_NEAR(result.y, 0.0, 1e-9);
    EXPECT_NEAR(result.theta, 0.0, 1e-9);
}

TEST(Pose2DTest, Inverse)
{
    Pose2D pose(2.0, 3.0, 0.5);

    Pose2D identity = pose * pose.inverse();

    EXPECT_NEAR(identity.x, 0.0, 1e-9);
    EXPECT_NEAR(identity.y, 0.0, 1e-9);
    EXPECT_NEAR(identity.theta, 0.0, 1e-9);
}

TEST(Pose2DTest, Between)
{
    Pose2D first(1.0, 2.0, 0.0);
    Pose2D second(3.0, 4.0, 0.0);

    Pose2D relative = first.between(second);

    EXPECT_NEAR(relative.x, 2.0, 1e-9);
    EXPECT_NEAR(relative.y, 2.0, 1e-9);
}

TEST(Pose2DTest, TransformPoint)
{
    constexpr double pi = 3.14159265358979323846;

    Pose2D pose(1.0, 2.0, pi / 2.0);

    Eigen::Vector2d point(1.0, 0.0);

    Eigen::Vector2d result = pose.transform_point(point);

    EXPECT_NEAR(result.x(), 1.0, 1e-9);
    EXPECT_NEAR(result.y(), 3.0, 1e-9);
}

