
#include "pose_graph_slam_cpp/graph/loop_closure.hpp"

#include <cmath>
#include <stdexcept>

namespace pose_graph_slam_cpp
{

LoopClosureDetector::LoopClosureDetector(
    const LoopClosureOptions& options)
    : options_(options),
      icp_([&options]()
      {
          ICPOptions icp_options;
          icp_options.max_correspondence_distance =
              options.max_correspondence_distance;
          icp_options.min_correspondences =
              options.min_correspondences;

          return icp_options;
      }())
{
    if (!std::isfinite(options_.search_radius) ||
        options_.search_radius <= 0.0)
    {
        throw std::invalid_argument(
            "Loop closure search radius must be positive");
    }

    if (!std::isfinite(options_.max_icp_rmse) ||
        options_.max_icp_rmse <= 0.0)
    {
        throw std::invalid_argument(
            "Maximum ICP RMSE must be positive");
    }
}

bool LoopClosureDetector::detect_and_add(
    const Keyframe& current,
    const std::vector<Keyframe>& previous_keyframes,
    PoseGraph& graph) const
{
    const Keyframe* best_candidate = nullptr;
    double best_distance = options_.search_radius;

    // Find the closest sufficiently old keyframe.
    for (const auto& candidate : previous_keyframes)
    {
        if (candidate.id >= current.id)
        {
            continue;
        }

        if (current.id - candidate.id <
            options_.min_keyframe_separation)
        {
            continue;
        }

        // Do not add a duplicate loop-closure edge.
        bool already_connected = false;

        for (const auto& edge : graph.edges())
        {
            if (edge.type == EdgeType::LOOP_CLOSURE &&
                edge.from_id == candidate.id &&
                edge.to_id == current.id)
            {
                already_connected = true;
                break;
            }
        }

        if (already_connected)
        {
            continue;
        }

        const double dx = current.pose.x - candidate.pose.x;
        const double dy = current.pose.y - candidate.pose.y;
        const double distance = std::hypot(dx, dy);

        if (distance < best_distance)
        {
            best_distance = distance;
            best_candidate = &candidate;
        }
    }

    if (best_candidate == nullptr)
    {
        return false;
    }

    // Align the current scan into the candidate scan frame.
    const ICPResult result = icp_.align(
        current.scan,
        best_candidate->scan);

    if (!result.success ||
        !result.converged ||
        result.rmse > options_.max_icp_rmse ||
        result.num_correspondences < options_.min_correspondences)
    {
        return false;
    }

    Edge loop_edge;

    loop_edge.from_id = best_candidate->id;
    loop_edge.to_id = current.id;

    // ICP maps current-frame points into candidate-frame coordinates.
    // This is the relative measurement X_candidate^-1 * X_current.
    loop_edge.measurement = result.transform;

    loop_edge.type = EdgeType::LOOP_CLOSURE;
    loop_edge.information = Eigen::Matrix3d::Identity();

    graph.add_edge(loop_edge);

    return true;
}

}  // namespace pose_graph_slam_cpp
