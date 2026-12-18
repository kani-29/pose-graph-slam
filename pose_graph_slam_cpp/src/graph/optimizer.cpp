
#include "pose_graph_slam_cpp/graph/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>

#include "pose_graph_slam_cpp/core/se2.hpp"

namespace pose_graph_slam_cpp
{
namespace
{

using Vector3 = Eigen::Vector3d;
using Matrix3 = Eigen::Matrix3d;

Vector3 calculate_residual(
    const Pose2D& pose_i,
    const Pose2D& pose_j,
    const Edge& edge)
{
    const Pose2D predicted = pose_i.between(pose_j);

    const Pose2D error_pose =
        edge.measurement.inverse() * predicted;

    return SE2::log(error_pose);
}

Pose2D perturb_pose(
    const Pose2D& pose,
    int dimension,
    double amount)
{
    Pose2D result = pose;

    if (dimension == 0)
    {
        result.x += amount;
    }
    else if (dimension == 1)
    {
        result.y += amount;
    }
    else
    {
        result.theta += amount;
    }

    return result;
}

Matrix3 numerical_jacobian(
    const Pose2D& pose_i,
    const Pose2D& pose_j,
    const Edge& edge,
    bool perturb_first,
    double epsilon)
{
    Matrix3 jacobian;

    for (int dimension = 0; dimension < 3; ++dimension)
    {
        const Pose2D plus = perturb_pose(
            perturb_first ? pose_i : pose_j,
            dimension,
            epsilon);

        const Pose2D minus = perturb_pose(
            perturb_first ? pose_i : pose_j,
            dimension,
            -epsilon);

        const Vector3 residual_plus = perturb_first
            ? calculate_residual(plus, pose_j, edge)
            : calculate_residual(pose_i, plus, edge);

        const Vector3 residual_minus = perturb_first
            ? calculate_residual(minus, pose_j, edge)
            : calculate_residual(pose_i, minus, edge);

        jacobian.col(dimension) =
            (residual_plus - residual_minus) / (2.0 * epsilon);
    }

    return jacobian;
}

double huber_cost(double squared_error, double delta)
{
    const double error = std::sqrt(std::max(0.0, squared_error));

    if (error <= delta)
    {
        return squared_error;
    }

    return 2.0 * delta * error - delta * delta;
}

double huber_weight(double squared_error, double delta)
{
    const double error = std::sqrt(std::max(0.0, squared_error));

    if (error <= delta || error < 1e-12)
    {
        return 1.0;
    }

    return delta / error;
}

double calculate_total_error(const PoseGraph& graph, double huber_delta)
{
    double total_error = 0.0;

    for (const Edge& edge : graph.edges())
    {
        const Vertex* vertex_i = graph.vertex(edge.from_id);
        const Vertex* vertex_j = graph.vertex(edge.to_id);

        if (vertex_i == nullptr || vertex_j == nullptr)
        {
            continue;
        }

        const Vector3 residual = calculate_residual(
            vertex_i->pose,
            vertex_j->pose,
            edge);

        const double squared_error =
            residual.dot(edge.information * residual);

        total_error += huber_cost(
            squared_error,
            std::min(huber_delta, edge.robust_kernel_delta));
        }

    return total_error;
}

}  // namespace


PoseGraphOptimizer::PoseGraphOptimizer(
    const OptimizerOptions& options)
    : options_(options)
{
    if (options_.max_iterations == 0 ||
        options_.numerical_epsilon <= 0.0 ||
        options_.convergence_threshold <= 0.0 ||
        options_.damping < 0.0 ||
        options_.huber_delta <= 0.0)
    {
        throw std::invalid_argument(
            "Invalid pose graph optimizer configuration");
    }
}

OptimizerResult PoseGraphOptimizer::optimize(
    PoseGraph& graph) const
{
    OptimizerResult result;

    if (graph.vertex_count() < 2 || graph.edge_count() == 0)
    {
        return result;
    }

    // Assign a 3D optimization variable to each non-fixed vertex.
    std::unordered_map<std::size_t, Eigen::Index> offsets;

    Eigen::Index variable_count = 0;

    for (const Vertex& vertex : graph.vertices())
    {
        if (!vertex.fixed)
        {
            offsets[vertex.id] = variable_count;
            variable_count += 3;
        }
    }

    if (variable_count == 0)
    {
        return result;
    }

    result.initial_error = calculate_total_error(graph, options_.huber_delta);
    result.final_error = result.initial_error;

    for (std::size_t iteration = 0;
         iteration < options_.max_iterations;
         ++iteration)
    {
        Eigen::MatrixXd H =
            Eigen::MatrixXd::Zero(variable_count, variable_count);

        Eigen::VectorXd b =
            Eigen::VectorXd::Zero(variable_count);

        for (const Edge& edge : graph.edges())
        {
            const Vertex* vertex_i = graph.vertex(edge.from_id);
            const Vertex* vertex_j = graph.vertex(edge.to_id);

            if (vertex_i == nullptr || vertex_j == nullptr)
            {
                continue;
            }

            const Pose2D pose_i = vertex_i->pose;
            const Pose2D pose_j = vertex_j->pose;

            const Vector3 residual = calculate_residual(
                pose_i, pose_j, edge);

            const Matrix3& information = edge.information;

            const double squared_error =
                residual.dot(information * residual);

            const double robust_delta = std::min(
                options_.huber_delta,
                edge.robust_kernel_delta);

            const double weight = huber_weight(
                squared_error,
                robust_delta);

            const Matrix3 J_i = numerical_jacobian(
                pose_i, pose_j, edge,
                true, options_.numerical_epsilon);

            const Matrix3 J_j = numerical_jacobian(
                pose_i, pose_j, edge,
                false, options_.numerical_epsilon);

            const Matrix3 weighted_information =
                weight * information;

            const auto offset_i = offsets.find(edge.from_id);
            const auto offset_j = offsets.find(edge.to_id);

            if (offset_i != offsets.end())
            {
                const Eigen::Index i = offset_i->second;

                H.block<3, 3>(i, i) +=
                    J_i.transpose() *
                    weighted_information * J_i;

                b.segment<3>(i) +=
                    J_i.transpose() *
                    weighted_information * residual;
            }

            if (offset_j != offsets.end())
            {
                const Eigen::Index j = offset_j->second;

                H.block<3, 3>(j, j) +=
                    J_j.transpose() *
                    weighted_information * J_j;

                b.segment<3>(j) +=
                    J_j.transpose() *
                    weighted_information * residual;
            }

            if (offset_i != offsets.end() &&
                offset_j != offsets.end())
            {
                const Eigen::Index i = offset_i->second;
                const Eigen::Index j = offset_j->second;

                const Matrix3 H_ij =
                    J_i.transpose() *
                    weighted_information * J_j;

                H.block<3, 3>(i, j) += H_ij;
                H.block<3, 3>(j, i) += H_ij.transpose();
            }
        }

        // Damping improves numerical stability.
        H.diagonal().array() += options_.damping;

        const Eigen::VectorXd increment = H.ldlt().solve(-b);

        if (!increment.allFinite())
        {
            return result;
        }

        // Backtrack if the full Gauss-Newton step increases robust cost.
        std::vector<Pose2D> original_poses;
        original_poses.reserve(offsets.size());
        for (const auto& entry : offsets)
        {
            original_poses.push_back(graph.vertex(entry.first)->pose);
        }

        const double previous_error = result.final_error;
        double step_scale = 1.0;
        bool accepted = false;
        for (int attempt = 0; attempt < 12; ++attempt)
        {
            std::size_t pose_index = 0;
            for (const auto& entry : offsets)
            {
                const Eigen::Vector3d delta =
                    step_scale * increment.segment<3>(entry.second);
                const Pose2D& old_pose = original_poses[pose_index++];
                graph.update_vertex_pose(entry.first, Pose2D(
                    old_pose.x + delta(0), old_pose.y + delta(1),
                    old_pose.theta + delta(2)));
            }
            const double candidate_error =
                calculate_total_error(graph, options_.huber_delta);
            if (std::isfinite(candidate_error) &&
                candidate_error <= previous_error)
            {
                result.final_error = candidate_error;
                accepted = true;
                break;
            }
            pose_index = 0;
            for (const auto& entry : offsets)
                graph.update_vertex_pose(entry.first, original_poses[pose_index++]);
            step_scale *= 0.5;
        }

        if (!accepted)
            break;

        result.iterations = iteration + 1;
        if ((step_scale * increment).norm() < options_.convergence_threshold)
        {
            result.converged = true;
            break;
        }
    }

    result.success = std::isfinite(result.final_error);

    return result;
}

}  // namespace pose_graph_slam_cpp
