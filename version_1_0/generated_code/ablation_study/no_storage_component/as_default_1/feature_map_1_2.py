import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary


class HadamardAndCZModulatedFeatureMap(BaseFeatureMap):
    """
    Hadamard and Controlled-Z Modulated Feature Map.

    This feature map begins by applying Hadamard gates to all qubits, ensuring the circuit starts in an
    equal superposition. The 80-dimensional classical input is partitioned into 8 sequential layers (assuming
    10 qubits, hence 10 features per layer). In each layer, the 10 features are encoded via R_y rotations,
    where each rotation is given by R_y(2π * alpha * x) with a fixed normalization factor alpha. After the
    rotation operations within a layer, full pairwise entanglement is established using CZ gates between every
    pair of qubits. This layered approach maintains each feature’s contribution while enhancing nonlinear
    inter-qubit correlations through entanglement.

    Formula:
      U(x) = (⊗_{q=1}^{10} H_q) ∏_{j=1}^{8} [ (∏_{i=1}^{10} R_y(2π * alpha * x_{10(j-1)+i})) · (∏_{q<r} CZ_{q,r}) ]

    Args:
        BaseFeatureMap: The base feature map class to be extended.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, alpha: float = 1.0) -> None:
        """
        Initialize the Hadamard and CZ modulated feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers (data encoding repetitions). Defaults to 8.
            alpha (float, optional): Normalization factor for scaling the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hadamard and CZ modulated feature map.

        The circuit performs the following steps:
          1. Applies Hadamard gates to all qubits to create an equal superposition.
          2. For each layer, extracts a group of features and applies R_y rotations on each qubit using the angle
             2π * alpha * x_feature.
          3. After the rotations in each layer, applies CZ gates between every pair of qubits to introduce full
             pairwise entanglement.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * layers, ). Expected to be 80-dimensional for 10 qubits
                            and 8 layers.
        """
        expected_length: int = self.n_qubits * self.layers  # For 10 qubits and 8 layers, expected length is 80
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")
        
        # Step 1: Apply Hadamard gate to all qubits
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=[wire])
        
        # Step 2 & 3: Process each layer
        for layer in range(self.layers):
            # Extract the corresponding group of features (10 features per layer)
            start_index: int = layer * self.n_qubits
            group: np.ndarray = x[start_index : start_index + self.n_qubits]
            
            # Apply R_y rotations for each qubit using angle = 2π * alpha * feature
            for i in range(self.n_qubits):
                angle: float = 2 * np.pi * self.alpha * group[i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply full pairwise entanglement using Controlled-Z (CZ) gates
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])
