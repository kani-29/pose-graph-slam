#pragma once 

#include "pose_graph_slam_cpp/types.hpp"

namespace pose_graph_slam_cpp
{

class MotionModel
{

public:
    
    // compute relative motion between two odometry poses

    Pose2 computeRelativeMotion(const Pose2 &previous_odom, const Pose2 &current_odom) const;

    // Apply relative motion to the previous SLAM pose
    Pose2 predict(cosnt Pose2 &previous_slam_pose,const Pose2 &relative_motion) const;

};


}