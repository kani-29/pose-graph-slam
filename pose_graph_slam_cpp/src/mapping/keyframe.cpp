
#include "pose_graph_slam_cpp/mapping/keyframe_manager.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>
namespace pose_graph_slam_cpp
{

KeyframeManager::KeyframeManager(const KeyframeOptions& options)
    : options_(options)
{
    if (!std::isfinite(options_.translation_threshold) ||
        options_.translation_threshold <= 0.0)
    {
        throw std::invalid_argument(
            "Translation threshold must be positive");
    }

    if (!std::isfinite(options_.rotation_threshold) ||
        options_.rotation_threshold <= 0.0)
    {
        throw std::invalid_argument(
            "Rotation threshold must be positive");
    }
}

bool KeyframeManager::should_create_keyframe(
    const Pose2D& current_pose) const
{
    // Always create the first keyframe.
    if (keyframes_.empty())
    {
        return true;
    }

    const Pose2D& previous_pose = keyframes_.back().pose;

    const double dx = current_pose.x - previous_pose.x;
    const double dy = current_pose.y - previous_pose.y;

    const double translation = std::hypot(dx, dy);

    const double rotation = std::abs(
        previous_pose.between(current_pose).theta);

    return translation >= options_.translation_threshold ||
           rotation >= options_.rotation_threshold;
}

bool KeyframeManager::add_keyframe(
    const Pose2D& pose,
    const PointCloud2D& scan,
    double timestamp)
{
    if (scan.empty())
    {
        return false;
    }

    if (!std::isfinite(timestamp))
    {
        throw std::invalid_argument(
            "Keyframe timestamp must be finite");
    }

    if (!should_create_keyframe(pose))
    {
        return false;
    }

    Keyframe keyframe;

    keyframe.id = keyframes_.size();
    keyframe.pose = pose;
    keyframe.scan = scan;
    keyframe.timestamp = timestamp;

    if (!keyframes_.empty())
    {
        keyframe.relative_pose =
            keyframes_.back().pose.between(pose);
    }

    keyframes_.push_back(std::move(keyframe));

    return true;
}

const std::vector<Keyframe>& KeyframeManager::keyframes() const
{
    return keyframes_;
}

const Keyframe* KeyframeManager::last_keyframe() const
{
    if (keyframes_.empty())
    {
        return nullptr;
    }

    return &keyframes_.back();
}

std::size_t KeyframeManager::size() const
{
    return keyframes_.size();
}

bool KeyframeManager::empty() const
{
    return keyframes_.empty();
}

}  // namespace pose_graph_slam_cpp
