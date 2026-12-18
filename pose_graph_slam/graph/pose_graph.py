
from .vertex import PoseVertex
from .edge import PoseEdge


class PoseGraph:

    def __init__(self, fix_first_vertex: bool = True):
        self.vertices: dict[int, PoseVertex] = {}
        self.edges: list[PoseEdge] = []
        self.fix_first_vertex = fix_first_vertex

    def add_vertex(self, vertex: PoseVertex) -> None:
        if vertex.id in self.vertices:
            raise ValueError(f"Vertex {vertex.id} already exists")

        if not self.vertices and self.fix_first_vertex:
            vertex.fixed = True

        self.vertices[vertex.id] = vertex

    def add_edge(self, edge: PoseEdge) -> None:
        if edge.from_id not in self.vertices:
            raise ValueError(
                f"Vertex {edge.from_id} does not exist"
            )

        if edge.to_id not in self.vertices:
            raise ValueError(
                f"Vertex {edge.to_id} does not exist"
            )

        self.edges.append(edge)

    def get_vertex(self, vertex_id: int) -> PoseVertex:
        if vertex_id not in self.vertices:
            raise KeyError(f"Vertex {vertex_id} does not exist")

        return self.vertices[vertex_id]

    def total_error(self) -> float:
        """Compute the sum of all edge errors."""
        total = 0.0

        for edge in self.edges:
            pose_i = self.vertices[edge.from_id].pose
            pose_j = self.vertices[edge.to_id].pose

            total += edge.chi_squared_error(pose_i, pose_j)

        return total

    def validate(self) -> bool:
        """Check graph connectivity references and fixed anchor."""
        for edge in self.edges:
            if edge.from_id not in self.vertices:
                raise ValueError("Edge references a missing vertex")

            if edge.to_id not in self.vertices:
                raise ValueError("Edge references a missing vertex")

        if self.vertices and self.fix_first_vertex:
            if not any(v.fixed for v in self.vertices.values()):
                raise ValueError("Pose graph has no fixed vertex")

        return True
