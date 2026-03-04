import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiPermutationGlobalLayeredFeatureMap(BaseFeatureMap):
    """Multi-Permutation Global Layered Feature Map.

    This feature map partitions the 80-dimensional input into 8 segments (layers) of 10 features each.
    Each layer is associated with a 10-qubit encoding. In a given layer l, the 10 features are encoded
    on the 10 qubits by applying the sequence of rotations:
      R_z(2πx) → R_x(2πx) → R_y(2πx) on each qubit using the corresponding feature value.
    After the rotations, a local entanglement block is applied using a ring of CNOT gates to entangle
    adjacent qubits. This is followed by two fixed permutation operators (P₁ and P₂) that reorder the
    qubits to provide alternative mixing patterns. 

    After processing all 8 layers, a dual-stage global entanglement is applied:
      • U_GP1: A controlled-phase network coupling qubits in a fixed pattern using ControlledPhaseShift gates.
      • U_GP2: An all-to-all entanglement stage using Controlled-Z (CZ) gates.

    The overall unitary is given by:
      U(x) = U_GP2 U_GP1 [∏_{l=1}^{8} (P₂ P₁ U_E^(l) U_R^(l)(x^(l)))]
    where for each layer l, 
      U_R^(l)(x^(l)) = ⨂_{j=1}^{10} [ R_z(2π x_{10(l-1)+j}) R_x(2π x_{10(l-1)+j}) R_y(2π x_{10(l-1)+j}) ]

    Note: This feature map is designed to work on an 80-dimensional input and a 10-qubit device.
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, segment_size: int = 10, gp1_phase: float = np.pi/4) -> None:
        """Initialize the Multi-Permutation Global Layered Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            n_layers (int, optional): Number of layers (segments). For an 80-dimensional input, default is 8.
            segment_size (int, optional): Number of features per layer. For an 80-dimensional input, default is 10.
            gp1_phase (float, optional): Phase angle for the global controlled-phase network. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.segment_size: int = segment_size
        self.gp1_phase: float = gp1_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Multi-Permutation Global Layered Feature Map.

        The circuit implementation follows these steps for each of the 8 layers:
          1. For each qubit j in the layer, encode the feature by applying R_z, R_x, and R_y rotations with angles
             computed as 2π times the corresponding feature value.
          2. Apply a local entanglement block realized as a ring of CNOT gates connecting adjacent qubits.
          3. Apply two fixed permutation operators (P₁ and P₂) by using SWAP gates with predetermined pairs.
        After processing all layers, apply a dual-stage global entanglement:
          • U_GP1: A controlled-phase network coupling qubits with a skip of 2.
          • U_GP2: An all-to-all Controlled-Z entanglement network.

        Args:
            x (np.ndarray): Input data vector of shape (n_layers * segment_size,). For default parameters, shape is (80,).
        """
        total_features = self.n_layers * self.segment_size
        if x.shape[0] != total_features:
            raise ValueError(f"Input data must be {total_features}-dimensional, got {x.shape[0]}")

        two_pi = 2 * np.pi

        # Process each layer
        for layer in range(self.n_layers):
            # For each qubit in the layer, encode its corresponding feature using rotations
            for qubit in range(self.n_qubits):
                feature_index = layer * self.segment_size + qubit
                angle = two_pi * x[feature_index]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # Local entanglement block: Ring of CNOT gates
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

            # Permutation Operator P₁: fixed permutation using SWAP gates
            # Example fixed pairs for P₁: swap qubits (0,5), (1,6), (2,7), (3,8), (4,9)
            p1_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
            for pair in p1_pairs:
                qml.SWAP(wires=[pair[0], pair[1]])

            # Permutation Operator P₂: alternative fixed permutation using SWAP gates
            # Example fixed pairs for P₂: swap qubits (0,9), (1,8), (2,7), (3,6), (4,5)
            p2_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
            for pair in p2_pairs:
                qml.SWAP(wires=[pair[0], pair[1]])

        # Dual-stage Global Entanglement
        # Stage 1: Global controlled-phase network (U_GP1)
        # Here, couple each qubit with the qubit two positions ahead in a ring pattern
        for qubit in range(self.n_qubits):
            target = (qubit + 2) % self.n_qubits
            qml.ControlledPhaseShift(phi=self.gp1_phase, wires=[qubit, target])

        # Stage 2: All-to-all entanglement using Controlled-Z (CZ) gates (U_GP2)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
