import numpy as np
import pennylane as qml
from typing import List, Optional
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Covariance-Ordered Global Entangled Feature Map.

    This quantum feature map implements a two-layer hierarchical encoding strategy. In the first layer, the
    80-dimensional input is first normalized using min-max scaling to map the features into [0, 1]. Then,
    a covariance-based global reordering is computed (if a covariance matrix is provided), and the ordered
    features are segmented into groups. Within each segment, features are encoded on qubits (assignment by
    feature index modulo the number of qubits) using rotation gates with rotation angle π*x, where the
    rotation axis is chosen in a cyclic order (Rz, Rx, Ry) based on the feature index modulo 3.

    After encoding each segment, a global entanglement layer is applied via a ring of CNOT gates connecting
    each qubit with its neighbor, with a closed loop from the last qubit back to the first. Optionally,
    a second hierarchical layer encoding (with the same segmentation and entanglement structure) can be
    applied to deepen the representation.

    The overall circuit is given by:

        U(x) = U^(2)(x) U^(1)(x)

    with U^(1)(x) = Π_{j=1}^{m} [ U_ent · U_seg^(1,j)(x) ] and U_ent a ring of CNOT gates.

    Note: Although the design is independent of the number of qubits, the generated circuit will be executed on
    a 10-qubit simulator. Hence, features are mapped to qubits via modulo arithmetic.
    """

    def __init__(
        self,
        n_qubits: int,
        n_segments: int = 4,
        second_layer: bool = False,
        covariance_matrix: Optional[np.ndarray] = None
    ) -> None:
        """Initialize the Hierarchical Covariance-Ordered Global Entangled Feature Map.

        Args:
            n_qubits (int): Number of qubits, e.g., 10 for a 10-qubit simulator.
            n_segments (int, optional): Number of segments to partition the 80 features into for the first
                hierarchical layer. Default is 4.
            second_layer (bool, optional): Whether to apply a second hierarchical layer. Default is False.
            covariance_matrix (Optional[np.ndarray], optional): An 80x80 covariance matrix for the features.
                If provided, it is used to compute a global permutation ordering of the 80 features such that
                highly correlated features are adjacent. If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_segments: int = n_segments
        self.second_layer: bool = second_layer

        # Validate and compute global permutation based on covariance matrix if provided
        if covariance_matrix is not None:
            if covariance_matrix.shape != (80, 80):
                raise ValueError("covariance_matrix must be of shape (80, 80).")
            self.permutation: List[int] = self._compute_global_permutation(covariance_matrix)
        else:
            # Use identity permutation if no covariance matrix is provided
            self.permutation = list(range(80))

    def _compute_global_permutation(self, cov_matrix: np.ndarray) -> List[int]:
        """Compute a global permutation of feature indices (0 to 79) based on the covariance matrix.

        A greedy algorithm is used: start with the feature that has the highest overall absolute covariance
        with all other features and then iteratively append the feature that has the highest absolute covariance
        with the most recently selected feature.

        Args:
            cov_matrix (np.ndarray): An 80x80 covariance matrix.

        Returns:
            List[int]: A permutation (list) of feature indices ordered by their mutual correlations.
        """
        num_features: int = cov_matrix.shape[0]
        remaining = set(range(num_features))

        # Calculate total absolute covariance for each feature (ignoring self-covariance)
        total_cov = np.sum(np.abs(cov_matrix), axis=1) - np.abs(np.diag(cov_matrix))
        # Start with the feature with the highest total absolute covariance
        current = int(np.argmax(total_cov))
        permutation = [current]
        remaining.remove(current)

        # Iteratively select the feature most correlated (in absolute terms) with the last selected feature
        while remaining:
            last = permutation[-1]
            next_feature = max(remaining, key=lambda j: np.abs(cov_matrix[last, j]))
            permutation.append(next_feature)
            remaining.remove(next_feature)

        return permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Covariance-Ordered Global Entangled Feature Map.

        The circuit works as follows:
          1. Normalize the 80 input features via min-max scaling to the [0, 1] range.
          2. Reorder the features using a global permutation (computed via the covariance matrix if provided).
          3. Partition the reordered features into segments (n_segments groups).
          4. For each segment:
               a. Encode each feature by applying a rotation gate (angle = π * normalized feature value) on the
                  qubit given by (feature index mod n_qubits). The rotation axis is chosen cyclically using:
                      - Rz if (feature index mod 3) == 0
                      - Rx if (feature index mod 3) == 1
                      - Ry if (feature index mod 3) == 2
               b. Apply a global entanglement layer via a closed ring of CNOT gates connecting each qubit
                  to its neighbor.
          5. Optionally, if a second hierarchical layer is enabled, repeat step 4.

        Args:
            x (np.ndarray): Input data array of shape (80,), with features expected to be in arbitrary scale
                            (normalized to [0,1] via min-max scaling in this function).
        """
        # Step 1: Normalize input using min-max scaling
        x_min = np.min(x)
        x_max = np.max(x)
        if x_max != x_min:
            x_norm = (x - x_min) / (x_max - x_min)
        else:
            # If all features are equal, set them to a constant value (e.g., 0.5)
            x_norm = np.full_like(x, 0.5)

        # Step 2: Reorder features using the global permutation
        global_perm: List[int] = self.permutation  # permutation is a list of 80 feature indices

        # Step 3: Partition the reordered features into segments
        total_features: int = 80
        segments: List[List[int]] = []
        segment_size: int = total_features // self.n_segments
        remainder: int = total_features % self.n_segments
        start: int = 0
        for i in range(self.n_segments):
            # Distribute the remainder across the first few segments
            extra: int = 1 if i < remainder else 0
            end: int = start + segment_size + extra
            segments.append(global_perm[start:end])
            start = end

        # Helper function: apply encoding for a given segment
        def encode_segment(segment: List[int]) -> None:
            for feature_idx in segment:
                angle: float = np.pi * x_norm[feature_idx]
                # Determine qubit assignment based on global feature index modulo n_qubits
                qubit: int = feature_idx % self.n_qubits
                # Choose rotation gate based on feature index modulo 3
                if feature_idx % 3 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                elif feature_idx % 3 == 1:
                    qml.RX(phi=angle, wires=[qubit])
                elif feature_idx % 3 == 2:
                    qml.RY(phi=angle, wires=[qubit])

        # Helper function: apply the global ring entanglement layer using CNOT gates
        def apply_entanglement() -> None:
            for q in range(self.n_qubits):
                target: int = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])

        # First hierarchical layer
        for segment in segments:
            encode_segment(segment)
            apply_entanglement()

        # Optional second hierarchical layer
        if self.second_layer:
            for segment in segments:
                encode_segment(segment)
                apply_entanglement()

        return
