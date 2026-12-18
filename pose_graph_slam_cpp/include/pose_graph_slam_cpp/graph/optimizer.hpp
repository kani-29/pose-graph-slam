
#pragma once

#include <cstddef>

#include "pose_graph_slam_cpp/graph/pose_graph.hpp"

namespace pose_graph_slam_cpp
{

struct OptimizerOptions
{
    std::size_t max_iterations{20};

    double numerical_epsilon{1e-6};

    double convergence_threshold{1e-6};

    double damping{1e-6};

    double huber_delta{1.0};
};

struct OptimizerResult
{
    bool success{false};
    bool converged{false};

    std::size_t iterations{0};

    double initial_error{0.0};
    double final_error{0.0};
};

class PoseGraphOptimizer
{
public:
    explicit PoseGraphOptimizer(
        const OptimizerOptions& options = OptimizerOptions{});

    OptimizerResult optimize(PoseGraph& graph) const;

private:
    OptimizerOptions options_;
};

}  // namespace pose_graph_slam_cpp
