import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary


class EnhancedAlternatingReuploadingFeatureMap(BaseFeatureMap):
    """
    Enhanced Alternating Reuploading Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers (each of 10 features) and applies a data reuploading strategy.
    In odd layers (1st, 3rd, 5th, 7th), each qubit undergoes RX-RY-RZ rotations with angles 2π*x and is followed by a ring entangler
    (CNOTs in a closed cycle). In even layers (2nd, 4th, 6th, 8th), each qubit undergoes RY-RZ-RX rotations and a ladder entangler
    (CNOTs between sequential qubits).

    The design leverages alternating rotation orders and entanglement structures to enhance the encoding of quantum features.

    Args:
        n_qubits (int): Number of qubits. For this feature map, it should be 10 to match the 80-dimensional input.
        n_layers (int, optional): Number of layers. Defaults to 8.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8) -> None:
        """Initialize the Enhanced Alternating Reuploading Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Enhanced Alternating Reuploading Feature Map.

        The input x is an 80-dimensional vector (from PCA) and is partitioned into 8 layers, each handling 10 features.
        For each layer:
          - The rotation angles are determined as 2π times the normalized feature value.
          - Odd layers (1st, 3rd, 5th, 7th) use the RX-RY-RZ sequence and a ring entangler (closed cycle of CNOTs).
          - Even layers (2nd, 4th, 6th, 8th) use the RY-RZ-RX sequence and a ladder entangler (sequential chain of CNOTs).

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Extract the segment of 10 features for the current layer
            start_idx = layer * self.n_qubits
            end_idx = (layer + 1) * self.n_qubits
            layer_features = x[start_idx:end_idx]

            # Odd layers in 1-indexed counting correspond to even indices (0, 2, 4, 6)
            if layer % 2 == 0:
                # Apply RX, then RY, then RZ rotations on each qubit
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * layer_features[qubit]
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                
                # Ring entangler: apply CNOT from each qubit to the next (with wrap-around)
                for qubit in range(self.n_qubits):
                    target = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])
            else:
                # Even layers: Apply RY, then RZ, then RX rotations on each qubit
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * layer_features[qubit]
                    qml.RY(phi=angle, wires=[qubit])
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RX(phi=angle, wires=[qubit])
                
                # Ladder entangler: apply CNOT from qubit j to qubit j+1 (sequential chain)
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
