import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EnhancedLayeredBlockRotationFeatureMap(BaseFeatureMap):
    """Enhanced Layered Block-Rotation with Multi-Pattern Entanglement feature map.

    This feature map divides the 80 input features into 10 non-overlapping groups, each assigned to a qubit,
    and applies an alternating sequence of single-qubit rotations. For every qubit, the circuit applies a series
    of RZ and RY rotations, where each rotation angle is computed as a linear function of the corresponding
    input feature scaled by a precomputed constant (beta for RZ and alpha for RY). Subsequently, the circuit
    employs a cyclic ring entanglement layer followed by a ladder entanglement layer to establish both global
    and local correlations. Optionally, a low-depth compensatory error mitigation layer can be applied.

    Args:
        BaseFeatureMap: Base class for feature maps.
    """

    def __init__(self, n_qubits: int, layers: int = 1, error_mitigation: bool = False,
                 alpha: np.ndarray = None, beta: np.ndarray = None) -> None:
        """Initialize the Enhanced Layered Block-Rotation Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            layers (int, optional): Number of repeated layer blocks. Defaults to 1.
            error_mitigation (bool, optional): Whether to apply a compensatory error mitigation layer. Defaults to False.
            alpha (np.ndarray, optional): Scaling factors for RY rotations, of shape (n_qubits, 8). Defaults to ones if not provided.
            beta (np.ndarray, optional): Scaling factors for RZ rotations, of shape (n_qubits, 8). Defaults to ones if not provided.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.error_mitigation: bool = error_mitigation

        # Initialize scaling factors; if not provided, default to ones
        if alpha is None:
            self.alpha = np.ones((n_qubits, 8))
        else:
            self.alpha = alpha
        if beta is None:
            self.beta = np.ones((n_qubits, 8))
        else:
            self.beta = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map using the provided 80-dimensional input vector.
        
        The 80 input features are split into 10 non-overlapping groups of 8 features each. On each qubit,
        an alternating sequence of RZ and RY rotations is applied using scaling factors beta and alpha respectively.
        Afterwards, a cyclic ring entanglement layer connects all qubits in a closed loop, and a ladder entanglement
        layer connects adjacent even-indexed pairs to capture fine local correlations. Optionally, a compensatory
        RX rotation is applied on every qubit for error mitigation.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != self.n_qubits * 8:
            raise ValueError(f"Input feature vector must have {self.n_qubits * 8} elements, got {x.shape[0]}.")
        
        # Repeat the layered structure for the specified number of layers
        for layer in range(self.layers):
            # Apply block rotations: each qubit is rotated based on its corresponding 8 features
            for qubit in range(self.n_qubits):
                for j in range(8):
                    feature_index = 8 * qubit + j
                    angle = x[feature_index]
                    # RZ rotation with angle scaled by beta
                    qml.RZ(phi=self.beta[qubit, j] * angle, wires=[qubit])
                    # RY rotation with angle scaled by alpha
                    qml.RY(phi=self.alpha[qubit, j] * angle, wires=[qubit])
            
            # Cyclic ring entanglement: entangle each qubit with its neighbor, and close the ring
            for qubit in range(self.n_qubits - 1):
                qml.CZ(wires=[qubit, qubit + 1])
            qml.CZ(wires=[self.n_qubits - 1, 0])
            
            # Ladder entanglement: entangle even-indexed qubits with their immediate neighbor
            for qubit in range(0, self.n_qubits, 2):
                if qubit + 1 < self.n_qubits:
                    qml.CZ(wires=[qubit, qubit + 1])
            
            # Optional error mitigation layer: apply a low-depth RX rotation to counteract noise
            if self.error_mitigation:
                for qubit in range(self.n_qubits):
                    qml.RX(phi=np.pi/32, wires=[qubit])
