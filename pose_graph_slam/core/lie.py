
import numpy as np
import math

class SE2Lie:

    @staticmethod
    def hat(xi: np.ndarray) -> np.ndarray:
        """
        Convert a 3D Lie algebra vector into a 3x3 matrix.

        xi = [rho_x, rho_y, phi]
        """

        xi = np.asarray(xi, dtype=np.float64)

        if xi.shape != (3,):
            raise ValueError("Expected a 3D vector")

        rho_x, rho_y, phi = xi

        return np.array([
            [0.0, -phi, rho_x],
            [phi, 0.0, rho_y],
            [0.0, 0.0, 0.0]
        ])

    @staticmethod
    def vee(X: np.ndarray) -> np.ndarray:
        """
        Convert a 3x3 se(2) matrix into a 3D vector.
        """

        X = np.asarray(X, dtype=np.float64)

        if X.shape != (3, 3):
            raise ValueError("Expected a 3x3 matrix")

        return np.array([
            X[0, 2],
            X[1, 2],
            X[1, 0]
        ])

    @staticmethod
    def _compute_V(phi: float) -> np.ndarray:
        """
        Compute the SE(2) translation Jacobian V(phi).
        """

        if abs(phi) < 1e-8:

            phi2 = phi * phi

            A = 1.0 - phi2 / 6.0
            B = phi / 2.0 - phi * phi2 / 24.0

        else:

            A = np.sin(phi) / phi
            B = (1.0 - np.cos(phi)) / phi

        return np.array([
            [A, -B],
            [B, A]
        ])

    @staticmethod
    def exp(xi: np.ndarray) -> np.ndarray:
        """
        Exponential map: se(2) -> SE(2).
        """

        xi = np.asarray(xi, dtype=np.float64)

        if xi.shape != (3,):
            raise ValueError("Expected a 3D vector")

        rho = xi[:2]
        phi = xi[2]

        c = np.cos(phi)
        s = np.sin(phi)

        R = np.array([
            [c, -s],
            [s, c]
        ])

        V = SE2Lie._compute_V(phi)

        t = V @ rho

        T = np.eye(3, dtype=np.float64)

        T[:2, :2] = R
        T[:2, 2] = t

        return T

    @staticmethod
    def log(T: np.ndarray) -> np.ndarray:
        """
        Logarithm map: SE(2) -> se(2) vector.
        """

        T = np.asarray(T, dtype=np.float64)

        if T.shape != (3, 3):
            raise ValueError("Expected a 3x3 matrix")

        R = T[:2, :2]
        t = T[:2, 2]

        phi = np.arctan2(R[1, 0], R[0, 0])

        if abs(phi) < 1e-8:

            phi2 = phi * phi
            a = 1.0 - phi2 / 12.0

        else:

            half_phi = phi / 2.0

            a = half_phi / np.tan(half_phi)

        V_inv = np.array([
            [a, phi / 2.0],
            [-phi / 2.0, a]
        ])

        rho = V_inv @ t

        return np.array([
            rho[0],
            rho[1],
            phi
        ])

    @staticmethod
    def left_perturb(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """
        Apply a left-multiplicative pose perturbation.

        T_new = Exp(delta) @ T
        """

        return SE2Lie.exp(delta) @ T

    @staticmethod
    def right_perturb(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """
        Apply a right-multiplicative pose perturbation.

        T_new = T @ Exp(delta)
        """

        return T @ SE2Lie.exp(delta)


    
    @staticmethod
    def ad(xi: np.ndarray) -> np.ndarray:
        """
        Lie algebra adjoint matrix for se(2).
        """
        rho_x, rho_y, phi = xi

        return np.array([
            [0.0, -phi, rho_y],
            [phi, 0.0, -rho_x],
            [0.0, 0.0, 0.0],
        ], dtype=np.float64)

    @staticmethod
    def left_jacobian_inverse(xi: np.ndarray) -> np.ndarray:
        """
        Inverse left Jacobian of SE(2).

        Uses a matrix series to calculate the left Jacobian.
        """
        A = SE2Lie.ad(xi)

        J = np.eye(3, dtype=np.float64)
        A_power = np.eye(3, dtype=np.float64)

        for n in range(1, 40):
            A_power = A_power @ A
            term = A_power / float(math.factorial(n + 1))
            J += term

            if np.linalg.norm(term, ord=np.inf) < 1e-14:
                break

        if not np.all(np.isfinite(J)):
            raise FloatingPointError("Invalid SE(2) left Jacobian")

        return np.linalg.inv(J)
    


    @staticmethod
    def right_jacobian_inverse(xi: np.ndarray) -> np.ndarray:
        """
        Inverse right Jacobian of SE(2).

        J_r(xi) = J_l(-xi)
        """
        return SE2Lie.left_jacobian_inverse(-xi)


