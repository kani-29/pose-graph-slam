from dataclasses import dataclass
import math 

@dataclass
class Pose2D:
    x:float =0.0
    y:float =0.0
    theta:float=0.0

    def __post__init__(self):
        self.theta=self.normalize_angle(self.theta)

    @staticmethod
    def normalize_angle(angle:float)->float:
        return (angle+math.pi)%(2.0*math.pi)-math.pi

    def as_vector(self):
        return [self.x,self.y,self.theta]

    def __repr__(self):
        return (
            f"Pose2D(x={self.x:.4f}, "
            f"y={self.y:.4f}, "
            f"theta={self.theta:.4f})"
        )
    
    
