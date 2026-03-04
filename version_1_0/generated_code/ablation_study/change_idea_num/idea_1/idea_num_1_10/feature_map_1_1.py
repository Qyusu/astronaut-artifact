import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if needed


class DistributedRotationGlobalEntanglement(BaseFeatureMap):
    """
    Distributed Rotation with Global Entanglement feature map.

    This feature map first divides an 80-dimensional input vector evenly among the available qubits.
    On each qubit, a deterministic sequence of alternating RY and RZ rotations is applied,
    where each rotation angle is computed as π times the corresponding normalized feature value.
    After the local rotations, a global entanglement layer is applied using Controlled-Z (CZ) gates
    arranged in a ring topology. Optionally, this entanglement layer can be repeated for multiple rounds
    to capture higher-order correlations.

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        n_entanglement_rounds (int): Number of extra entanglement rounds (L >= 1). Default is 1.
    """

    def __init__(self, n_qubits: int = 10, n_entanglement_rounds: int = 1) -> None:
        """
        Initialize the DistributedRotationGlobalEntanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_entanglement_rounds (int, optional): Number of entanglement rounds (L). Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_entanglement_rounds: int = n_entanglement_rounds

    def feature_map(self, x: np.ndarray) -> None:
        """
        Apply the feature map to the quantum circuit.

        The function encodes an 80-dimensional input vector into a quantum state by distributing the features
        across the qubits. For each qubit, a block of features is sequentially encoded using alternating RY and
        RZ rotations with angles computed as π * feature_value. A global entanglement layer is then applied
        using CZ gates arranged in a ring topology across the qubits. This entanglement layer can be repeated
        for multiple rounds to capture higher-order correlations.

        Args:
            x (np.ndarray): 1D input data array of shape (80,).
        """
        num_features = len(x)
        if num_features % self.n_qubits != 0:
            raise ValueError(f"Input feature vector length {num_features} is not divisible by number of qubits {self.n_qubits}.")

        # Determine the number of features to encode per qubit
        features_per_qubit = num_features // self.n_qubits

        # Apply local rotations on each qubit using the allocated features
        for qubit in range(self.n_qubits):
            # Slice the input vector for the current qubit
            start_idx = qubit * features_per_qubit
            end_idx = start_idx + features_per_qubit
            local_features = x[start_idx:end_idx]

            # Apply alternating rotations: even indices -> RY, odd indices -> RZ
            for idx, feature in enumerate(local_features):
                angle = np.pi * feature
                if idx % 2 == 0:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # Apply global entanglement layers using CZ gates arranged in a ring topology
        for _ in range(self.n_entanglement_rounds):
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
