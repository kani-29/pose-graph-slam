
import numpy as np

from ..core.se2 import SE2
from ..graph.edge import PoseEdge
from ..graph.pose_graph import PoseGraph

from .detector import LoopClosureDetector
from .verifier import LoopClosureVerifier


class LoopClosureManager:

    def __init__(
        self,
        pose_graph: PoseGraph,
        detector: LoopClosureDetector | None = None,
        verifier: LoopClosureVerifier | None = None,
    ):
        self.pose_graph = pose_graph

        self.detector = detector or LoopClosureDetector()
        self.verifier = verifier or LoopClosureVerifier()

    def process(
        self,
        current_keyframe,
        keyframes: list,
    ) -> list[dict]:
        """
        Detect and add verified loop closures for a new keyframe.

        The current keyframe must already have a corresponding
        vertex in the pose graph.

        Returns a list of verification results.
        """

        if current_keyframe.id not in self.pose_graph.vertices:
            raise ValueError(
                f"Current keyframe {current_keyframe.id} "
                "is missing from the pose graph"
            )

        candidates = self.detector.detect_candidates(
            current=current_keyframe,
            keyframes=keyframes,
        )

        results = []

        for candidate in candidates:

            if candidate.id not in self.pose_graph.vertices:
                continue

            if self._loop_edge_exists(
                candidate.id,
                current_keyframe.id,
            ):
                continue

            # Predicted transform from current scan frame
            # into the historical candidate scan frame.
            initial_guess = SE2.between(
                candidate.pose,
                current_keyframe.pose,
            )

            verification = self.verifier.verify(
                current_scan=current_keyframe.scan,
                candidate_scan=candidate.scan,
                initial_guess=initial_guess,
            )

            result = {
                "candidate_id": candidate.id,
                "current_id": current_keyframe.id,
                **verification,
                "edge_added": False,
            }

            if not verification["accepted"]:
                results.append(result)
                continue

            information = verification["information"]

            if information is None:
                result["reason"] = (
                    "Accepted alignment has no information matrix"
                )
                results.append(result)
                continue

            edge = PoseEdge(
                from_id=candidate.id,
                to_id=current_keyframe.id,
                measurement=verification["transform"],
                information=information,
                edge_type="loop_closure",
            )

            self.pose_graph.add_edge(edge)

            result["edge_added"] = True
            results.append(result)

        return results

    def _loop_edge_exists(
        self,
        from_id: int,
        to_id: int,
    ) -> bool:

        for edge in self.pose_graph.edges:

            if edge.edge_type != "loop_closure":
                continue

            same_direction = (
                edge.from_id == from_id
                and edge.to_id == to_id
            )

            reverse_direction = (
                edge.from_id == to_id
                and edge.to_id == from_id
            )

            if same_direction or reverse_direction:
                return True

        return False
