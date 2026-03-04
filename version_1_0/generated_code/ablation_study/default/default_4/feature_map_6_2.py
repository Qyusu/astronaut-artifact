import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformStarGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Uniform Star Global Entanglement Feature Map.

    This feature map segments an 80-dimensional PCA-reduced input into 8 blocks of 10 features each.
    In each layer, every qubit is rotated via an R_y gate with an angle computed as:

        angle = alpha * π * x_feature

    where alpha is a uniform scaling factor (default 1.0) applied to all blocks. After the R_y rotations in each layer,
    a simple chain entanglement is implemented using sequential CNOT gates connecting adjacent qubits
    (i.e., qubit 0 to 1, 1 to 2, …, 8 to 9). Finally, a global star entanglement layer is applied where a designated hub
    qubit (qubit 0) is connected via CNOT gates to all other qubits, concentrating the global correlations.

    The overall quantum circuit is given by:

        |Φ(x)⟩ = U_star ⋅ ∏_(j=1)^8 [ (∏_(i=1)^9 CNOT(i, i+1)) ⋅ (∏_(i=1)^10 R_y(α π ⋅ x_(10*(j-1)+i)) ) ] |0⟩^(⊗10)

    with

        U_star = ∏_(i=2)^(10) CNOT(1, i)

    Note: In this implementation, qubit indices are 0-indexed, so the hub qubit is taken as qubit 0 and
    the chain entanglement is applied over qubits 0 to 9.

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha (float): Uniform scaling factor for the R_y rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha: float = 1.0) -> None:
        """Initialize the Uniform Star Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks). For an 80-dimensional input, default is 8.
            alpha (float): Uniform scaling factor for the R_y rotations. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Star Global Entanglement Feature Map.
        
        The input x is expected to be an 80-dimensional vector (8 layers × 10 qubits).
        For each layer (block):
          1. Apply an R_y rotation on each qubit with angle = alpha * π * x_feature,
             where x_feature is the corresponding feature of the block.
          2. Apply a chain entanglement via sequential CNOT gates connecting adjacent qubits.
        After processing all layers, apply a final global star entanglement in which the hub qubit (qubit 0) is
        entangled with all other qubits via CNOT gates.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Process each layer
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply R_y rotations for the current block
            for qubit in range(self.n_qubits):
                feature_index = block_start + qubit
                angle = self.alpha * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)
            
            # Apply chain entanglement within this layer: sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i+1])
        
        # Apply final global star entanglement: Hub at qubit 0 connected to all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
