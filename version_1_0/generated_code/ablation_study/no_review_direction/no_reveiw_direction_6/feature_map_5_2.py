import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class QubitSpecificScalingWithExpandedOffsetEntanglement(BaseFeatureMap):
    """
    Qubit-Specific Scaling with Expanded Offset Entanglement Feature Map.

    This feature map partitions the 80-dimensional PCA-reduced input into 8 layers using a round-robin scheme, ensuring a balanced
    distribution of features across layers. Unlike uniform scaling per layer, each qubit j in layer l is assigned a distinct scaling
    factor s_{l,j} based on offline statistical analysis. The rotation angle on qubit j in layer l is computed as:
        angle = s_{l,j} * π * x[8*j+l]
    and the rotations are applied in the order R_Z followed by R_X.

    Following the rotations, a robust five-stage entanglement process is applied:
      1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
      2. Star-pattern entanglement: CNOT from a central hub qubit (default 0) to every other qubit.
      3. Offset entanglement with offset 5: CNOT from qubit j to (j+5) mod n_qubits.
      4. Offset entanglement with offset 3: CNOT from qubit j to (j+3) mod n_qubits.
      5. Offset entanglement with offset 7: CNOT from qubit j to (j+7) mod n_qubits.

    This design captures both local and global correlations through qubit-specific encoding and an extensive entanglement scheme.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None) -> None:
        """
        Initialize the Qubit-Specific Scaling with Expanded Offset Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (e.g., 10).
            n_layers (int, optional): Number of layers to partition the input (should be 8 for an 80-dimensional input).
            hub (int, optional): The hub qubit used in the star-pattern entanglement. Default is 0.
            scaling_factors (list, optional): A 2D list of scaling factors of shape (n_layers, n_qubits),
                                              where scaling_factors[l][j] is the scaling factor for qubit j in layer l.
                                              If None, defaults to 1.0 for all qubits in all layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.hub = hub

        if scaling_factors is None:
            # Default: use a scaling factor of 1.0 for each qubit in each layer
            self.scaling_factors = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors to have {n_layers} layers, got {len(scaling_factors)}")
            for l in range(n_layers):
                if len(scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Expected scaling_factors[{l}] to have {n_qubits} elements, got {len(scaling_factors[l])}")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Qubit-Specific Scaling with Expanded Offset Entanglement feature map.

        The 80-dimensional input is partitioned into n_layers layers using a round-robin assignment. For each layer l (0 ≤ l < n_layers) and
        each qubit j (0 ≤ j < n_qubits), the feature x[8*j+l] is encoded by applying R_Z and R_X rotations with an angle computed as:
            angle = scaling_factors[l][j] * π * x[8*j+l]
        The rotations are applied in the order: R_Z followed by R_X.

        After the rotations for a given layer, the following entanglement stages are applied sequentially:
            1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
            2. Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
            3. Offset entanglement with offset 5: CNOT from qubit j to (j+5) mod n_qubits.
            4. Offset entanglement with offset 3: CNOT from qubit j to (j+3) mod n_qubits.
            5. Offset entanglement with offset 7: CNOT from qubit j to (j+7) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        # Apply encoding and entanglement for each layer
        for l in range(self.n_layers):
            # Qubit-specific rotations for layer l
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # x[8*j + l]
                angle = self.scaling_factors[l][j] * np.pi * x[feature_index]
                # Apply R_Z followed by R_X
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # Entanglement Stage 1: Circular (nearest-neighbor) entanglement
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 2: Star-pattern entanglement (hub-based)
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Entanglement Stage 3: Offset entanglement with offset 5
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 4: Offset entanglement with offset 3
            for j in range(self.n_qubits):
                target = (j + 3) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Entanglement Stage 5: Offset entanglement with offset 7
            for j in range(self.n_qubits):
                target = (j + 7) % self.n_qubits
                qml.CNOT(wires=[j, target])
