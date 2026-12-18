
#pragma once

#include <cstddef>
#include <vector>

#include "pose_graph_slam_cpp/graph/edge.hpp"
#include "pose_graph_slam_cpp/graph/vertex.hpp"

namespace pose_graph_slam_cpp
{

class PoseGraph
{
public:
    std::size_t add_vertex(
        const Pose2D& pose,
        bool fixed = false);

    void add_edge(const Edge& edge);

    const Vertex* vertex(std::size_t id) const;
    Vertex* vertex(std::size_t id);

    const std::vector<Vertex>& vertices() const;
    const std::vector<Edge>& edges() const;

    std::size_t vertex_count() const;
    std::size_t edge_count() const;
    bool empty() const;

    void update_vertex_pose(
        std::size_t id,
        const Pose2D& pose);

private:
    std::vector<Vertex> vertices_;
    std::vector<Edge> edges_;

    std::size_t find_vertex_index(std::size_t id) const;
};

}