import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below this line if needed.


class FullyConnectedMultiLayerQuantumFeatureMapWithAdaptiveEntanglement(BaseFeatureMap):
    """
    Fully Connected Multi-Layer Quantum Feature Map with Adaptive Entanglement

    This feature map encodes an 80-dimensional input vector (PCA-reduced) into a quantum state on a
    register of qubits using a modulo-based cyclic assignment. In each rotation layer, every qubit
    applies a rotation gate whose angle is given by:

        theta = alpha_j * x[(j * n_qubits + q) mod 80]

    where the rotation axis cycles among {RZ, RX, RY} and the constant alpha_j is chosen from
    the set {π, π/2, 3π/4} in a cyclic manner. After every two rotation layers, a fully connected
    entanglement layer is applied across all qubits using CNOT gates between every pair of qubits
    (q, p) for 0 ≤ q < p < n_qubits. This alternating sequence of rotation layers and entanglement
    layers embeds classical information into the quantum state while capturing global inter-feature
    correlations.

    The overall unitary is given by:

        U(x) = Πₖ [ U_ent · U_rot^(k)(x) ]

    with U_rot^(k)(x) representing the rotation layer and U_ent the entanglement layer applied
    after every two rotation layers.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8) -> None:
        """
        Initialize the Fully Connected Multi-Layer Quantum Feature Map with Adaptive Entanglement.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            n_layers (int, optional): Total number of rotation layers. An entanglement layer is applied after
                                      every two rotation layers. Default is 8 (suitable for 80 input features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

        # Define cycle-specific rotation scaling factors (alpha_j) chosen cyclically from the set
        self.alpha_list = [np.pi, np.pi/2, 3 * np.pi/4]

        # Define the rotation gates to be applied; the gate used in layer j is selected cyclically from [RZ, RX, RY]
        self.rotation_gates = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Fully Connected Multi-Layer Quantum Feature Map with Adaptive Entanglement.
        The 80-dimensional input vector is distributed across the qubits in a round-robin fashion.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Loop over each rotation layer
        for layer in range(self.n_layers):
            # Select the rotation gate and the scaling factor for this layer in a cyclic manner
            gate_index = layer % len(self.rotation_gates)
            rotation_gate = self.rotation_gates[gate_index]
            alpha = self.alpha_list[layer % len(self.alpha_list)]

            # Apply single-qubit rotations on each qubit with angle computed from the input data
            for q in range(self.n_qubits):
                # Modulo-based assignment of input feature to qubit q in this layer
                feature_index = (layer * self.n_qubits + q) % 80
                angle = alpha * x[feature_index]
                # Apply the chosen rotation gate (RZ, RX, or RY) with the computed angle
                rotation_gate(phi=angle, wires=[q])

            # After every two rotation layers, apply a fully connected entanglement layer
            if (layer + 1) % 2 == 0:
                # Apply CNOT between every pair of distinct qubits (fully connected entanglement)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
