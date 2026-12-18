
#pragma once

#include <vector>

#include "pose_graph_slam_cpp/mapping/keyframe.hpp"

namespace pose_graph_slam_cpp
{

struct KeyframeOptions
{
    double translation_threshold{0.3};
    double rotation_threshold{0.2};
};

class KeyframeManager
{
public:
    explicit KeyframeManager(
        const KeyframeOptions& options = KeyframeOptions{});

    bool should_create_keyframe(const Pose2D& current_pose) const;

    bool add_keyframe(
        const Pose2D& pose,
        const PointCloud2D& scan,
        double timestamp);

    const std::vector<Keyframe>& keyframes() const;

    const Keyframe* last_keyframe() const;

    std::size_t size() const;

    bool empty() const;

private:
    KeyframeOptions options_;
    std::vector<Keyframe> keyframes_;
};

}  // namespace pose_graph_slam_cpp
