import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BlockRotationGlobalInterBlockEntanglementFeatureMap(BaseFeatureMap):
    """
    Block Rotation with Global Inter-Block Entanglement feature map.

    This feature map divides an 80-dimensional PCA-reduced MNIST sample into a number of layers,
    with each layer processing a block of features equal to the number of qubits (default 10).
    Before encoding, each individual feature is normalized using a min-max normalization (or any
    adaptive approach) to ensure its value spans the complete [0,1] range, and then scaled by
    2π to determine the rotation angle for an RY gate.

    Within each layer (block), a fixed intra-block entanglement is applied using a CNOT ladder
    to capture local correlations. Between consecutive layers, an inter-block entanglement layer
    is applied via fixed Controlled-Z (CZ) gates with a predetermined connectivity pattern to
    incorporate global correlations. The overall circuit is given by:

        Φ(x) = [∏_{l=1}^{num_layers} (E_inter^(l) · E_intra^(l) · ⨂_{j=1}^{n_qubits} RY(2π · norm(x_{l*n_qubits+j})))] |0⟩^(⊗ n_qubits)

    where norm(x) = (x - normalization_min) / (normalization_max - normalization_min).

    Note:
      - The input x must be an 80-dimensional vector.
      - The number of layers multiplied by n_qubits must equal 80. For a 10-qubit simulator, the default
        is num_layers = 8.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8,
                 normalization_min: float = 0.0, normalization_max: float = 1.0) -> None:
        """
        Initialize the Block Rotation with Global Inter-Block Entanglement feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_layers (int, optional): Number of layers (blocks) the input is divided into. Default is 8.
            normalization_min (float, optional): Minimum value for min-max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for min-max normalization. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.normalization_min: float = normalization_min
        self.normalization_max: float = normalization_max

        if self.normalization_max == self.normalization_min:
            raise ValueError("normalization_max and normalization_min must be different.")

        # Ensure that the total number of features equals 80
        if self.n_qubits * self.num_layers != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_layers must equal 80. Received {self.n_qubits} * {self.num_layers} != 80.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Block Rotation with Global Inter-Block Entanglement feature map.

        For each layer:
          1. Normalize each of the 10 features using min-max normalization and compute the rotation angle as 2π * normalized_value.
          2. Apply an RY rotation on each qubit with the computed angle.
          3. Apply an intra-block entanglement layer using a CNOT ladder connecting adjacent qubits.
          4. If not the last layer, apply an inter-block entanglement layer using CZ gates with a predetermined 
             connectivity pattern to enhance global correlations.

        Args:
            x (np.ndarray): An 80-dimensional input vector (each element ideally in [0,1], though normalization is applied).
        """
        # Process each layer (block) sequentially
        for layer in range(self.num_layers):
            # For the current layer, process each qubit
            for qubit in range(self.n_qubits):
                feature_index: int = layer * self.n_qubits + qubit
                # Normalize the feature using min-max scaling
                normalized_value: float = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)
                # Compute the rotation angle by scaling to [0, 2π]
                theta: float = 2 * np.pi * normalized_value
                # Apply the RY rotation on the corresponding qubit
                qml.RY(phi=theta, wires=[qubit])
            
            # Apply the intra-block entanglement using a CNOT ladder on all qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
            
            # Apply the inter-block (global) entanglement layer between consecutive layers
            # Only apply if this is not the last layer
            if layer < self.num_layers - 1:
                # Example connectivity: connect qubit j with qubit j + n_qubits//2 for j in [0, n_qubits//2)
                half: int = self.n_qubits // 2
                for j in range(half):
                    qml.CZ(wires=[j, j + half])
