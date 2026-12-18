#include "pose_graph_slam_cpp/motion_model.hpp"

namespace pose_graph_slam_cpp
{

Pose2 MotionModel::computeRelativeMotion(
    const Pose2 &previous_odom,
    const Pose2 &current_odom
) const
{
    return between(previous_odom, current_odom);
}

Pose2 MotionModel::predict(
    const Pose2 &previous_slam_pose,
    const Pose2 &relative_motion
) const
{
    return compose(previous_slam_pose, relative_motion);
}

}