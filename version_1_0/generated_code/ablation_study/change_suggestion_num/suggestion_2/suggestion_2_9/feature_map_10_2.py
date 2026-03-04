import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RedundantEncodingWithSimplifiedDualCycleEntanglementFeatureMap(BaseFeatureMap):
    """
    Redundant Encoding with Simplified Dual-Cycle Entanglement (No Permutation) Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into 10 groups of 8 features,
    with each group being encoded on a dedicated qubit. Each qubit undergoes two successive rounds of
    alternating RZ and RY rotations. The rotation angle for a given feature is calculated as:

      angle = (alpha * π + beta * δ_{ij}) * feature,

    where δ_{ij} is the normalized variance of the feature, computed as (feature * (1 - feature)) / 0.25.

    Following the local encoding, a dual-cycle entanglement scheme is applied:
      1. U_ring: A standard cyclic ring entanglement layer using CNOT gates between adjacent qubits.
      2. U_ring^(rev): A reversed cyclic ring entanglement layer to reinforce global integration.

    This implementation deliberately omits any permutation operator to maintain locality while
    still capturing global correlations.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5) -> None:
        """Initialize the feature map with fixed rotation scaling parameters.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it is expected to be 10.
            alpha (float, optional): Multiplier for the π term in the rotation angle. Defaults to 1.0.
            beta (float, optional): Multiplier for the variance term in the rotation angle. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The circuit comprises the following stages:
          1. Redundant Local Encoding:
             - Partition the 80 features into 10 groups of 8 features each.
             - For each qubit, apply two successive rounds of rotations.
             - For each feature in a group, compute:
                   δ = (feature * (1 - feature)) / 0.25
                   angle = (alpha * π + beta * δ) * feature
             - Apply an RZ rotation followed by an RY rotation with the computed angle.
          2. Dual-Cycle Entanglement:
             a. First cycle (U_ring): Apply CNOT gates between adjacent qubits in a cyclic ring.
             b. Second cycle (U_ring^(rev)): Apply CNOT gates following the reverse qubit order.

        Args:
            x (np.ndarray): Input vector of shape (80,).
        """
        # Validate input dimensions
        if x.shape[0] != 80:
            raise ValueError(f"Expected input vector of length 80, got {x.shape[0]}.")

        # Validate that features can be evenly partitioned among qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) does not evenly divide 80 features.")

        group_size: int = 80 // self.n_qubits

        # 1. Redundant Local Encoding
        for rep in range(2):
            for i in range(self.n_qubits):
                # Get the group of features corresponding to qubit i
                group_features = x[i * group_size: (i + 1) * group_size]
                for feature in group_features:
                    # Compute normalized variance factor for the feature
                    delta: float = (feature * (1 - feature)) / 0.25
                    angle: float = (self.alpha * np.pi + self.beta * delta) * feature
                    # Apply alternating rotations: first an RZ then an RY
                    qml.RZ(phi=angle, wires=[i])
                    qml.RY(phi=angle, wires=[i])

        # 2. Dual-Cycle Entanglement Stage
        # 2a. First cycle: Standard cyclic ring entanglement (U_ring)
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[i, next_qubit])

        # 2b. Second cycle: Reversed cyclic ring entanglement (U_ring^(rev))
        reversed_order = list(reversed(range(self.n_qubits)))
        for i in range(self.n_qubits):
            next_qubit: int = (i + 1) % self.n_qubits
            qml.CNOT(wires=[reversed_order[i], reversed_order[next_qubit]])
