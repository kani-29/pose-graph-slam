import numpy as np 
from .pose2d import Pose2D


class SE2:

    @staticmethod
    def from_pose(pose: Pose2D)->np.ndarray:

        c=np.cos(pose.theta)
        s=np.sin(pose.theta)

        return np.array([
            [c,-s,pose.x],
            [s,c,pose.y],
            [0,0,1]
        ],dtype=np.float64)

    @staticmethod
    def to_pose(T: np.ndarray)->Pose2D:

        if T.shape!=(3,3):
            raise ValueError("expected a 3x3 transformation matrix")

        theta=np.arctan2(T[1,0],T[0,0])

        return Pose2D(x=T[0,2],y=T[1,2],theta=theta)

    @staticmethod
    def inverse(T: np.ndarray)->np.ndarray:

        R=T[:2,:2]
        t=T[:2,2]

        R_inv=R.T

        t_inv=-R_inv@t 

        T_inv=np.eye(3)

        T_inv[:2,:2]=R_inv
        T_inv[:2,2]=t_inv

        return T_inv

    @staticmethod
    def compose(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
        return T1 @ T2

    @staticmethod
    def between(T1: np.ndarray, T2: np.ndarray) -> np.ndarray:
        return SE2.inverse(T1) @ T2

    @staticmethod
    def transform_point(T: np.ndarray, point: np.ndarray):

        point_h = np.array([
            point[0],
            point[1],
            1.0
        ])

        transformed = T @ point_h

        return transformed[:2]


    
    @staticmethod
    def adjoint(T: np.ndarray) -> np.ndarray:
        """
        Compute the SE(2) adjoint matrix.

        Twist ordering: [rho_x, rho_y, phi].
        """
        R = T[:2, :2]
        t = T[:2, 2]

        return np.array([
            [R[0, 0], R[0, 1], t[1]],
            [R[1, 0], R[1, 1], -t[0]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
