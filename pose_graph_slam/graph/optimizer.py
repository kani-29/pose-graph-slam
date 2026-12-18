
import warnings

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, lsmr, MatrixRankWarning

from ..core.lie import SE2Lie
from ..core.se2 import SE2


def wrap_angle(angle: float) -> float:
    """Normalize an angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def residual_difference(r_plus: np.ndarray, r_minus: np.ndarray) -> np.ndarray:
    """Subtract two SE(2) residuals while handling angle wrapping."""
    difference = np.asarray(r_plus - r_minus, dtype=np.float64).copy()
    difference[2] = wrap_angle(difference[2])
    return difference


class PoseGraphOptimizer:
    """
    Shared functionality for pose graph optimization.

    Pose updates use left perturbations:

        T_new = Exp(delta) @ T

    The numerical Jacobian is the default until the analytical
    Jacobian has been verified against finite differences.
    """

    def __init__(
        self,
        max_iterations: int = 20,
        tolerance: float = 1e-6,
        finite_difference_epsilon: float = 1e-6,
        use_analytical_jacobians: bool = False,
    ):
        if max_iterations <= 0:
            raise ValueError("max_iterations must be positive")

        if tolerance <= 0.0:
            raise ValueError("tolerance must be positive")

        if finite_difference_epsilon <= 0.0:
            raise ValueError("finite_difference_epsilon must be positive")

        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.finite_difference_epsilon = finite_difference_epsilon
        self.use_analytical_jacobians = use_analytical_jacobians

    # ---------------------------------------------------------
    # Graph utilities
    # ---------------------------------------------------------

    def _validate_graph(self, graph):
        """Validate graph structure before optimization."""
        if not graph.vertices:
            raise ValueError("Cannot optimize an empty pose graph")

        if not graph.edges:
            raise ValueError("Pose graph contains no edges")

        graph.validate()

        fixed_vertices = [
            vertex for vertex in graph.vertices.values()
            if vertex.fixed
        ]

        if not fixed_vertices:
            raise ValueError(
                "At least one pose vertex must be fixed "
                "to remove gauge freedom"
            )

    def _get_variable_vertices(self, graph):
        """Return IDs of all non-fixed vertices in sorted order."""
        return sorted(
            vertex_id
            for vertex_id, vertex in graph.vertices.items()
            if not vertex.fixed
        )

    def _compute_total_error(self, graph) -> float:
        """Calculate the total weighted squared residual."""
        return float(graph.total_error())

    # ---------------------------------------------------------
    # Residual calculation
    # ---------------------------------------------------------

    @staticmethod
    def _residual_from_poses(edge, pose_i, pose_j):
        """
        Compute the SE(2) pose-graph residual.

        predicted = inv(T_i) @ T_j
        error     = inv(Z_ij) @ predicted
        residual  = Log(error)
        """
        measurement_inverse = SE2.inverse(edge.measurement)

        predicted = SE2.between(pose_i, pose_j)

        error_transform = measurement_inverse @ predicted

        return SE2Lie.log(error_transform)

    def _edge_residual(self, graph, edge) -> np.ndarray:
        """Calculate the residual for one graph edge."""
        pose_i = graph.vertices[edge.from_id].pose
        pose_j = graph.vertices[edge.to_id].pose

        return self._residual_from_poses(edge, pose_i, pose_j)

    # ---------------------------------------------------------
    # Numerical Jacobians
    # ---------------------------------------------------------

    def _numerical_jacobian(self, graph, edge, vertex_id):
        """
        Calculate a central finite-difference Jacobian.

        Perturbation convention:

            T_perturbed = Exp(delta) @ T
        """
        epsilon = self.finite_difference_epsilon

        pose_i = graph.vertices[edge.from_id].pose
        pose_j = graph.vertices[edge.to_id].pose

        if vertex_id == edge.from_id:
            original_pose = pose_i
        elif vertex_id == edge.to_id:
            original_pose = pose_j
        else:
            raise ValueError("Vertex is not connected to this edge")

        jacobian = np.zeros((3, 3), dtype=np.float64)

        for column in range(3):
            delta = np.zeros(3, dtype=np.float64)
            delta[column] = epsilon

            positive_pose = SE2Lie.exp(delta) @ original_pose

            delta[column] = -epsilon
            negative_pose = SE2Lie.exp(delta) @ original_pose

            if vertex_id == edge.from_id:
                residual_plus = self._residual_from_poses(
                    edge, positive_pose, pose_j
                )
                residual_minus = self._residual_from_poses(
                    edge, negative_pose, pose_j
                )
            else:
                residual_plus = self._residual_from_poses(
                    edge, pose_i, positive_pose
                )
                residual_minus = self._residual_from_poses(
                    edge, pose_i, negative_pose
                )

            jacobian[:, column] = (
                residual_difference(residual_plus, residual_minus)
                / (2.0 * epsilon)
            )

        return jacobian

    def _numerical_jacobians(self, graph, edge):
        """Return Jacobians for both vertices connected by an edge."""
        J_i = self._numerical_jacobian(
            graph, edge, edge.from_id
        )

        J_j = self._numerical_jacobian(
            graph, edge, edge.to_id
        )

        return J_i, J_j

    # ---------------------------------------------------------
    # Analytical Jacobians
    # ---------------------------------------------------------

    def _analytical_jacobians(self, graph, edge):
        """
        Calculate analytical Jacobians for left pose perturbations.

        For:

            e = Log(inv(Z) @ inv(T_i) @ T_j)

        and:

            T_new = Exp(delta) @ T

        the Jacobians are:

            A   = Ad(inv(Z) @ inv(T_i))
            J_i = -Jl_inv(e) @ A
            J_j =  Jl_inv(e) @ A

        Verify these against numerical Jacobians before enabling
        analytical Jacobians in the optimizer.
        """
        pose_i = graph.vertices[edge.from_id].pose
        pose_j = graph.vertices[edge.to_id].pose

        residual = self._residual_from_poses(
            edge, pose_i, pose_j
        )

        Z_inverse = SE2.inverse(edge.measurement)
        T_i_inverse = SE2.inverse(pose_i)

        A_transform = Z_inverse @ T_i_inverse
        A = SE2.adjoint(A_transform)

        J_log = SE2Lie.left_jacobian_inverse(residual)

        J_i = -J_log @ A
        J_j = J_log @ A

        return J_i, J_j

    def _edge_jacobians(self, graph, edge):
        """Select the configured Jacobian implementation."""
        if self.use_analytical_jacobians:
            return self._analytical_jacobians(graph, edge)

        return self._numerical_jacobians(graph, edge)

    # ---------------------------------------------------------
    # Sparse linearization
    # ---------------------------------------------------------

    def _linearize(self, graph):
        """
        Construct the sparse Hessian and gradient.

        Normal equations:

            H delta = -g

        where:

            H = J.T @ Omega @ J
            g = J.T @ Omega @ residual

        Returns:
            H: sparse Hessian matrix
            gradient: gradient vector
            total_cost: current graph cost
            variable_ids: ordered IDs corresponding to delta
        """
        variable_ids = self._get_variable_vertices(graph)

        if not variable_ids:
            raise ValueError("No variable vertices to optimize")

        variable_index = {
            vertex_id: index
            for index, vertex_id in enumerate(variable_ids)
        }

        num_variables = len(variable_ids)
        state_dimension = 3 * num_variables

        H = lil_matrix(
            (state_dimension, state_dimension),
            dtype=np.float64,
        )

        gradient = np.zeros(
            state_dimension,
            dtype=np.float64,
        )

        total_cost = 0.0

        for edge in graph.edges:
            residual = self._edge_residual(graph, edge)

            information = edge.information

            total_cost += float(
                residual.T @ information @ residual
            )

            J_i, J_j = self._edge_jacobians(graph, edge)

            # Only include variable vertices.
            blocks = []

            if edge.from_id in variable_index:
                index_i = variable_index[edge.from_id]
                slice_i = slice(3 * index_i, 3 * index_i + 3)
                blocks.append((slice_i, J_i))

            if edge.to_id in variable_index:
                index_j = variable_index[edge.to_id]
                slice_j = slice(3 * index_j, 3 * index_j + 3)
                blocks.append((slice_j, J_j))

            # Accumulate gradient and Hessian blocks.
            for row_slice, J_a in blocks:
                gradient[row_slice] += (
                    J_a.T @ information @ residual
                )

                for col_slice, J_b in blocks:
                    H[row_slice, col_slice] += (
                        J_a.T @ information @ J_b
                    )

        return H.tocsr(), gradient, total_cost, variable_ids

    # ---------------------------------------------------------
    # Sparse linear-system solver
    # ---------------------------------------------------------

    @staticmethod
    def _solve_linear_system(H, gradient):
        """
        Solve the Gauss-Newton normal equations:

            H delta = -gradient

        Fall back to LSMR if sparse direct solving fails.
        """
        rhs = -np.asarray(gradient, dtype=np.float64)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)

                delta = spsolve(H, rhs)

            if not np.all(np.isfinite(delta)): # type: ignore
                raise np.linalg.LinAlgError(
                    "Sparse solver returned non-finite values"
                )

            return np.asarray(delta, dtype=np.float64)

        except (
            MatrixRankWarning,
            RuntimeError,
            ValueError,
            np.linalg.LinAlgError,
        ):
            result = lsmr(H, rhs)
            delta = result[0]

            if not np.all(np.isfinite(delta)):
                raise np.linalg.LinAlgError(
                    "LSMR returned non-finite values"
                )

            return np.asarray(delta, dtype=np.float64)

    # ---------------------------------------------------------
    # Pose updates
    # ---------------------------------------------------------

    @staticmethod
    def _apply_update(graph, delta, variable_ids):
        """
        Apply a left perturbation to each variable pose.

            T_new = Exp(delta_i) @ T_old
        """
        delta = np.asarray(delta, dtype=np.float64)

        expected_size = 3 * len(variable_ids)

        if delta.shape != (expected_size,):
            raise ValueError(
                f"Expected update shape ({expected_size},), "
                f"got {delta.shape}"
            )

        if not np.all(np.isfinite(delta)):
            raise ValueError("Update contains non-finite values")

        for index, vertex_id in enumerate(variable_ids):
            vertex = graph.vertices[vertex_id]

            pose_delta = delta[3 * index:3 * index + 3]

            updated_pose = (
                SE2Lie.exp(pose_delta) @ vertex.pose
            )

            vertex.set_pose(updated_pose)
