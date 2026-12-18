
import numpy as np
from scipy.sparse import diags

from .optimizer import PoseGraphOptimizer


class LevenbergMarquardtOptimizer(PoseGraphOptimizer):
    """
    Sparse Levenberg-Marquardt optimizer for an SE(2) pose graph.

    Solves:

        (H + lambda * D) delta = -gradient

    where D is the diagonal of H with a small positive floor.

    Uses adaptive damping and an accept/reject strategy.
    """

    def __init__(
        self,
        max_iterations: int = 30,
        tolerance: float = 1e-6,
        finite_difference_epsilon: float = 1e-6,
        initial_damping: float = 1e-3,
        min_damping: float = 1e-9,
        max_damping: float = 1e9,
        damping_increase: float = 10.0,
        damping_decrease: float = 0.3,
        max_damping_trials: int = 10,
        use_analytical_jacobians: bool = False,
    ):
        super().__init__(
            max_iterations=max_iterations,
            tolerance=tolerance,
            finite_difference_epsilon=finite_difference_epsilon,
            use_analytical_jacobians=use_analytical_jacobians,
        )

        if initial_damping <= 0.0:
            raise ValueError("initial_damping must be positive")

        if min_damping <= 0.0:
            raise ValueError("min_damping must be positive")

        if max_damping < min_damping:
            raise ValueError("max_damping must be >= min_damping")

        if not min_damping <= initial_damping <= max_damping:
            raise ValueError(
                "initial_damping must be between min_damping "
                "and max_damping"
            )

        if damping_increase <= 1.0:
            raise ValueError("damping_increase must be > 1")

        if not 0.0 < damping_decrease < 1.0:
            raise ValueError("damping_decrease must be between 0 and 1")

        if max_damping_trials <= 0:
            raise ValueError("max_damping_trials must be positive")

        self.initial_damping = initial_damping
        self.min_damping = min_damping
        self.max_damping = max_damping
        self.damping_increase = damping_increase
        self.damping_decrease = damping_decrease
        self.max_damping_trials = max_damping_trials

    # ---------------------------------------------------------
    # Damped linear system
    # ---------------------------------------------------------

    @staticmethod
    def _damping_matrix(H):
        """
        Construct diagonal scaling matrix D.

        D_ii = max(abs(H_ii), 1e-9)

        This is a diagonally scaled LM system.
        """
        diagonal = np.asarray(H.diagonal(), dtype=np.float64)

        diagonal = np.maximum(np.abs(diagonal), 1e-9)

        return diags(diagonal, format="csr")

    def _solve_lm_system(self, H, gradient, damping):
        """
        Solve the damped normal equations:

            (H + lambda * D) delta = -gradient
        """
        D = self._damping_matrix(H)

        H_damped = H + damping * D

        return self._solve_linear_system(
            H_damped,
            gradient,
        )

    # ---------------------------------------------------------
    # Optimization
    # ---------------------------------------------------------

   
    def optimize(self, graph):
        """
        Optimize the pose graph using gain-ratio LM.

        The graph cost is:

            E = sum(r.T @ Omega @ r)

        The gain ratio is computed using consistently scaled
        actual and predicted cost reductions.
        """
        self._validate_graph(graph)

        initial_error = self._compute_total_error(graph)

        if not np.isfinite(initial_error):
            raise ValueError("Initial graph error is not finite")

        current_error = initial_error
        damping = self.initial_damping

        variable_ids = self._get_variable_vertices(graph)

        history = [current_error]
        damping_history = [damping]
        gain_ratio_history = []

        converged = False
        iterations = 0
        accepted_steps = 0
        rejected_steps = 0
        message = "Maximum iterations reached"

        if not variable_ids:
            return {
                "success": True,
                "converged": True,
                "iterations": 0,
                "accepted_steps": 0,
                "rejected_steps": 0,
                "initial_error": initial_error,
                "final_error": current_error,
                "history": history,
                "damping_history": damping_history,
                "gain_ratio_history": gain_ratio_history,
                "final_damping": damping,
                "message": "All vertices are fixed",
            }

        rejection_multiplier = 2.0

        for iteration in range(self.max_iterations):
            iterations = iteration + 1

            H, gradient, _, variable_ids = self._linearize(graph)

            gradient_norm = float(np.linalg.norm(gradient))

            if gradient_norm < self.tolerance:
                converged = True
                message = "Gradient tolerance reached"
                break

            accepted = False

            for _ in range(self.max_damping_trials):
                try:
                    delta = self._solve_lm_system(
                        H,
                        gradient,
                        damping,
                    )
                except (
                    np.linalg.LinAlgError,
                    RuntimeError,
                    ValueError,
                ):
                    delta = None

                if delta is None or not np.all(np.isfinite(delta)):
                    rejected_steps += 1

                    damping = min(
                        damping * rejection_multiplier,
                        self.max_damping,
                    )
                    rejection_multiplier *= 2.0
                    damping_history.append(damping)

                    if damping >= self.max_damping:
                        message = "Maximum damping reached"
                        break

                    continue

                delta_norm = float(np.linalg.norm(delta))

                if delta_norm < self.tolerance:
                    converged = True
                    message = "Update tolerance reached"
                    accepted = True
                    break

                # Save original poses.
                original_poses = {
                    vertex_id: graph.vertices[vertex_id].pose.copy()
                    for vertex_id in variable_ids
                }

                # Predicted reduction for E = r.T @ Omega @ r.
                D = self._damping_matrix(H)
                predicted_reduction = float(
                    -2.0 * gradient @ delta
                    - delta @ (H @ delta)
                )

                # Equivalent expression using the damped system:
                # predicted_reduction = 2 * delta.T @ (
                #     damping * D @ delta - gradient
                # )

                # Apply candidate update.
                self._apply_update(
                    graph,
                    delta,
                    variable_ids,
                )

                candidate_error = self._compute_total_error(graph)

                actual_reduction = current_error - candidate_error

                if (
                    predicted_reduction > 0.0
                    and np.isfinite(candidate_error)
                ):
                    gain_ratio = (
                        actual_reduction / predicted_reduction
                    )
                else:
                    gain_ratio = -np.inf

                gain_ratio_history.append(float(gain_ratio))

                # Accept only a positive gain ratio and lower cost.
                if (
                    gain_ratio > 0.0
                    and actual_reduction > 0.0
                ):
                    previous_error = current_error
                    current_error = candidate_error

                    accepted_steps += 1
                    accepted = True
                    history.append(current_error)

                    # Nielsen damping update.
                    damping_factor = max(
                        1.0 / 3.0,
                        1.0 - (2.0 * gain_ratio - 1.0) ** 3,
                    )

                    damping = max(
                        damping * damping_factor,
                        self.min_damping,
                    )

                    rejection_multiplier = 2.0
                    damping_history.append(damping)

                    improvement = previous_error - current_error

                    if improvement <= self.tolerance * max(
                        1.0, abs(previous_error)
                    ):
                        converged = True
                        message = "Error improvement tolerance reached"

                    break

                # Reject candidate and restore original poses.
                for vertex_id, pose in original_poses.items():
                    graph.vertices[vertex_id].set_pose(pose)

                rejected_steps += 1

                damping = min(
                    damping * rejection_multiplier,
                    self.max_damping,
                )
                rejection_multiplier *= 2.0
                damping_history.append(damping)

                if damping >= self.max_damping:
                    message = "Maximum damping reached"
                    break

            if converged:
                break

            if not accepted:
                if message == "Maximum iterations reached":
                    message = "No acceptable LM step found"
                break

        final_error = self._compute_total_error(graph)

        return {
            "success": bool(
                np.isfinite(final_error)
                and final_error <= initial_error
            ),
            "converged": converged,
            "iterations": iterations,
            "accepted_steps": accepted_steps,
            "rejected_steps": rejected_steps,
            "initial_error": initial_error,
            "final_error": final_error,
            "history": history,
            "damping_history": damping_history,
            "gain_ratio_history": gain_ratio_history,
            "final_damping": damping,
            "message": message,
        }
