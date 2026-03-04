import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicBlockEncodingWithStarEntanglement(BaseFeatureMap):
    """Cyclic Block Encoding with Star Entanglement feature map.

    This feature map divides an 80-dimensional input into 8 blocks of 10 features and processes each block
    sequentially on a 10-qubit register. In each block, every qubit is rotated using an R_y gate with an angle
    of 2π times its corresponding normalized input value, achieving a linear embedding of the features.
    Immediately afterward, a star entanglement operation is applied. In this operation, a hub qubit is chosen
    in a round-robin manner (cycling through the qubit indices) so that the entanglement load is evenly distributed.
    The star entanglement is implemented by applying controlled-Z (CZ) gates between the designated hub and every
    other qubit in the register.
    
    Overall, the circuit is defined as:
      |Φ(x)⟩ = ∏ₗ₌₀⁷ ( U_star^(l) ⨂ᵢ₌₁¹⁰ R_y(2π x₍₁₀ₗ₊ᵢ₎) ) |0⟩
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Cyclic Block Encoding with Star Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the register. Default is 10.
            n_layers (int, optional): Number of layers (blocks) to partition the input features. Default is 8.
                                      (n_qubits * n_layers must equal the total number of input features, e.g., 80.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers  # For default settings, this should be 80

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cyclic Block Encoding with Star Entanglement feature map.
        
        The circuit is built in n_layers blocks. In each block:
          - Each qubit undergoes an R_y rotation with an angle given by 2π times its corresponding feature value.
          - A star entanglement operation is then performed: a hub qubit is selected in a round-robin manner (hub = layer mod n_qubits),
            and controlled-Z (CZ) gates are applied between the hub qubit and every other qubit.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,), where total_features = n_qubits * n_layers (default: 80).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")

        # Process each block (layer) of input features
        for layer in range(self.n_layers):
            # Apply R_y rotations on each qubit using the corresponding feature from the current block
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)

            # Select the hub qubit for this cycle in a round-robin manner
            hub = layer % self.n_qubits

            # Apply star entanglement: use the hub qubit to entangle with all other qubits via CZ gates
            for qubit in range(self.n_qubits):
                if qubit != hub:
                    qml.CZ(wires=[hub, qubit])
