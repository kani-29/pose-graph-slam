
#include "pose_graph_slam_cpp/graph/pose_graph.hpp"

#include <cmath>
#include <stdexcept>

namespace pose_graph_slam_cpp
{

std::size_t PoseGraph::add_vertex(
    const Pose2D& pose,
    bool fixed)
{
    const std::size_t id = vertices_.size();

    Vertex new_vertex;
    new_vertex.id = id;
    new_vertex.pose = pose;

    // Fix the first vertex to remove global gauge freedom.
    new_vertex.fixed = vertices_.empty() || fixed;

    vertices_.push_back(new_vertex);

    return id;
}

void PoseGraph::add_edge(const Edge& edge)
{
    if (edge.from_id == edge.to_id)
    {
        throw std::invalid_argument(
            "Pose graph edge cannot connect a vertex to itself");
    }

    if (vertex(edge.from_id) == nullptr ||
        vertex(edge.to_id) == nullptr)
    {
        throw std::invalid_argument(
            "Pose graph edge references an unknown vertex");
    }

    if (!std::isfinite(edge.measurement.x) ||
        !std::isfinite(edge.measurement.y) ||
        !std::isfinite(edge.measurement.theta))
    {
        throw std::invalid_argument(
            "Pose graph edge measurement must be finite");
    }

    if (!edge.information.allFinite())
    {
        throw std::invalid_argument(
            "Pose graph information matrix must be finite");
    }

    if (!std::isfinite(edge.robust_kernel_delta) ||
        edge.robust_kernel_delta <= 0.0)
    {
        throw std::invalid_argument(
            "Robust kernel delta must be positive");
    }

    edges_.push_back(edge);
}

std::size_t PoseGraph::find_vertex_index(std::size_t id) const
{
    for (std::size_t i = 0; i < vertices_.size(); ++i)
    {
        if (vertices_[i].id == id)
        {
            return i;
        }
    }

    return vertices_.size();
}

const Vertex* PoseGraph::vertex(std::size_t id) const
{
    const std::size_t index = find_vertex_index(id);

    if (index == vertices_.size())
    {
        return nullptr;
    }

    return &vertices_[index];
}

Vertex* PoseGraph::vertex(std::size_t id)
{
    const std::size_t index = find_vertex_index(id);

    if (index == vertices_.size())
    {
        return nullptr;
    }

    return &vertices_[index];
}

const std::vector<Vertex>& PoseGraph::vertices() const
{
    return vertices_;
}

const std::vector<Edge>& PoseGraph::edges() const
{
    return edges_;
}

std::size_t PoseGraph::vertex_count() const
{
    return vertices_.size();
}

std::size_t PoseGraph::edge_count() const
{
    return edges_.size();
}

bool PoseGraph::empty() const
{
    return vertices_.empty();
}

void PoseGraph::update_vertex_pose(
    std::size_t id,
    const Pose2D& pose)
{
    Vertex* selected_vertex = vertex(id);

    if (selected_vertex == nullptr)
    {
        throw std::out_of_range(
            "Cannot update an unknown pose graph vertex");
    }

    if (!std::isfinite(pose.x) ||
        !std::isfinite(pose.y) ||
        !std::isfinite(pose.theta))
    {
        throw std::invalid_argument(
            "Updated pose must be finite");
    }

    selected_vertex->pose = pose;
}

}  // namespace pose_graph_slam_cpp
