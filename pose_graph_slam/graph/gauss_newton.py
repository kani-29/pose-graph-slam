
import numpy as np

from .optimizer import PoseGraphOptimizer


class GaussNewtonOptimizer(PoseGraphOptimizer):
    """
    Sparse Gauss-Newton optimizer for an SE(2) pose graph.

    Uses:
        H delta = -g

    Pose updates:
        T_new = Exp(alpha * delta) @ T

    A backtracking line search is used to find an update
    that decreases the total graph error.
    """

    def __init__(
        self,
        max_iterations: int = 20,
        tolerance: float = 1e-6,
        finite_difference_epsilon: float = 1e-6,
        max_line_search_steps: int = 10,
        min_step_size: float = 1e-4,
        use_analytical_jacobians: bool = False,
    ):
        super().__init__(
            max_iterations=max_iterations,
            tolerance=tolerance,
            finite_difference_epsilon=finite_difference_epsilon,
            use_analytical_jacobians=use_analytical_jacobians,
        )

        if max_line_search_steps <= 0:
            raise ValueError("max_line_search_steps must be positive")

        if not 0.0 < min_step_size <= 1.0:
            raise ValueError("min_step_size must be in (0, 1]")

        self.max_line_search_steps = max_line_search_steps
        self.min_step_size = min_step_size

    # ---------------------------------------------------------
    # Backtracking line search
    # ---------------------------------------------------------

    def _line_search(
        self,
        graph,
        delta: np.ndarray,
        variable_ids: list[int],
        current_error: float,
    ):
        """
        Find a step size that reduces the total graph error.

        Returns:
            accepted: bool
            new_error: float
            step_size: float
        """
        # Save original poses so rejected updates can be undone.
        original_poses = {
            vertex_id: graph.vertices[vertex_id].pose.copy()
            for vertex_id in variable_ids
        }

        alpha = 1.0

        for _ in range(self.max_line_search_steps):
            scaled_delta = alpha * delta

            self._apply_update(
                graph,
                scaled_delta,
                variable_ids,
            )

            candidate_error = self._compute_total_error(graph)

            # Accept only a finite, strictly lower cost.
            if (
                np.isfinite(candidate_error)
                and candidate_error < current_error
            ):
                return True, candidate_error, alpha

            # Restore the original poses before trying a smaller step.
            for vertex_id, pose in original_poses.items():
                graph.vertices[vertex_id].set_pose(pose)

            alpha *= 0.5

            if alpha < self.min_step_size:
                break

        return False, current_error, 0.0

    # ---------------------------------------------------------
    # Optimization
    # ---------------------------------------------------------

    def optimize(self, graph):
        """
        Optimize all non-fixed poses in the graph.

        Returns:
            Dictionary containing optimization statistics.
        """
        self._validate_graph(graph)

        initial_error = self._compute_total_error(graph)

        if not np.isfinite(initial_error):
            raise ValueError("Initial graph error is not finite")

        current_error = initial_error

        variable_ids = self._get_variable_vertices(graph)

        history = [current_error]
        converged = False
        iterations = 0
        message = "Maximum iterations reached"

        if not variable_ids:
            return {
                "success": True,
                "converged": True,
                "iterations": 0,
                "initial_error": initial_error,
                "final_error": current_error,
                "history": history,
                "message": "All vertices are fixed",
            }

        for iteration in range(self.max_iterations):
            iterations = iteration + 1

            # 1. Linearize the graph.
            H, gradient, linearized_error, variable_ids = (
                self._linearize(graph)
            )

            # 2. Check gradient convergence.
            gradient_norm = float(np.linalg.norm(gradient))

            if gradient_norm < self.tolerance:
                converged = True
                message = "Gradient tolerance reached"
                break

            # 3. Solve H * delta = -gradient.
            delta = self._solve_linear_system(H, gradient)

            if not np.all(np.isfinite(delta)):
                message = "Linear solver produced non-finite update"
                break

            delta_norm = float(np.linalg.norm(delta))

            if delta_norm < self.tolerance:
                converged = True
                message = "Update tolerance reached"
                break

            # 4. Backtracking line search.
            accepted, new_error, step_size = self._line_search(
                graph,
                delta,
                variable_ids,
                current_error,
            )

            if not accepted:
                message = "Line search could not find a decreasing step"
                break

            previous_error = current_error
            current_error = new_error
            history.append(current_error)

            # 5. Check relative error improvement.
            improvement = previous_error - current_error

            if improvement <= self.tolerance * max(
                1.0, abs(previous_error)
            ):
                converged = True
                message = "Error improvement tolerance reached"
                break

        final_error = self._compute_total_error(graph)

        return {
            "success": bool(
                np.isfinite(final_error)
                and final_error <= initial_error
            ),
            "converged": converged,
            "iterations": iterations,
            "initial_error": initial_error,
            "final_error": final_error,
            "history": history,
            "message": message,
        }
