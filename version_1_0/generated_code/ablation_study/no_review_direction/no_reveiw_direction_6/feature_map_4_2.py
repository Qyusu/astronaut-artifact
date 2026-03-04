import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LayerSensitiveAdaptiveHybridWithQuadrupleEntanglement(BaseFeatureMap):
    """
    Layer-Sensitive Adaptive Hybrid with Quadruple Entanglement Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers via a round-robin assignment, such that for each layer l
    (l = 0,...,7), each qubit j (j = 0,...,9) is assigned the feature x[8*j + l]. The rotation angles are given by
    s_l * π * x[8*j+l], where s_l is a fixed scaling factor derived offline. The rotation ordering is layer-sensitive:
      - For layers in {0, 2, 4, 7}, the encoding applies R_Z followed by R_X rotations.
      - For layers in {1, 3, 5, 6}, the encoding applies R_X followed by R_Z rotations.

    After the rotations, a four-stage entanglement procedure is executed in the following order:
      1. Circular entanglement: CNOT between each qubit and its neighbor (qubit j to qubit (j+1) mod n_qubits).
      2. Star-pattern entanglement: CNOTs using qubit 0 as the hub, acting on all other qubits.
      3. Offset entanglement with offset 5: CNOT from each qubit j to qubit (j+5) mod n_qubits.
      4. Offset entanglement with offset 3: CNOT from each qubit j to qubit (j+3) mod n_qubits.

    The overall circuit thus robustly captures both local and global correlations, enhancing kernel expressivity for QSVM classification.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, scaling_factors: list = None) -> None:
        """
        Initialize the Layer-Sensitive Adaptive Hybrid with Quadruple Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (e.g., 10).
            n_layers (int, optional): Number of layers for encoding. Default is 8.
            hub (int, optional): The hub qubit for the star-pattern entanglement. Default is 0.
            scaling_factors (list, optional): List of scaling factors for each layer (length must be n_layers).
                                              Each rotation angle is computed as s * π * x. If None, defaults to [1.0]*n_layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        if scaling_factors is None:
            self.scaling_factors = [1.0 for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors of length {n_layers}, but got {len(scaling_factors)}")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Layer-Sensitive Adaptive Hybrid with Quadruple Entanglement feature map.

        The 80-dimensional input is divided into 'n_layers' layers using a round-robin scheme such that for each layer l
        (0 ≤ l < n_layers) and for each qubit j (0 ≤ j < n_qubits), the feature x[8*j + l] is used for encoding.

        For layers l in {0, 2, 4, 7}:
            Apply R_Z(s_l * π * x) followed by R_X(s_l * π * x) on qubit j.
        For layers l in {1, 3, 5, 6}:
            Apply R_X(s_l * π * x) followed by R_Z(s_l * π * x) on qubit j.

        Following the rotations, the circuit applies a four-stage entanglement sequence in the following order:
            1. Circular entanglement: CNOT from qubit j to qubit (j+1) mod n_qubits.
            2. Star-pattern entanglement: CNOT from the hub (qubit 0) to all other qubits.
            3. Offset entanglement (offset 5): CNOT from qubit j to qubit (j+5) mod n_qubits.
            4. Offset entanglement (offset 3): CNOT from qubit j to qubit (j+3) mod n_qubits.

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected {expected_dim}.")

        # Define layer groups for rotation ordering
        group_rz_then_rx = {0, 2, 4, 7}
        group_rx_then_rz = {1, 3, 5, 6}

        # Loop over each layer
        for l in range(self.n_layers):
            # Apply rotations for each qubit based on round-robin assignment
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # corresponds to x_{8j+l}
                angle = self.scaling_factors[l] * np.pi * x[feature_index]

                if l in group_rz_then_rx:
                    # For layers 0,2,4,7: apply R_Z followed by R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                elif l in group_rx_then_rz:
                    # For layers 1,3,5,6: apply R_X followed by R_Z
                    qml.RX(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    # Default ordering if layer not in any specified group (should not occur for l=0,...,7)
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])

            # Four-stage entanglement sequence
            # 1. Circular entanglement: connect each qubit to its nearest neighbor
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 2. Star-pattern entanglement: hub qubit (default 0) to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # 3. Offset entanglement with offset 5: connect qubit j to qubit (j+5) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 5) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 4. Offset entanglement with offset 3: connect qubit j to qubit (j+3) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 3) % self.n_qubits
                qml.CNOT(wires=[j, target])
