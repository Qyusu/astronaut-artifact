import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class OverlappingDataReuploadingMap(BaseFeatureMap):
    """Overlapping Data Re-uploading Map with Extended Rotations feature map class.

    This feature map cyclically encodes 80 input features across a 10-qubit circuit using an overlapping
    grouping strategy. In each layer, every qubit undergoes three consecutive rotation gates (RX, RY, and RZ)
    with rotation angles computed as linear functions of selected input features that are scaled by fixed
    coefficients (alpha, beta, gamma) derived from PCA variance ratios. An alternating entanglement pattern is
    applied: a ring configuration (using CNOTs in a circular pattern) in even layers and a staircase configuration
    (using adjacent qubit CNOTs) in odd layers, capturing both local and global inter-qubit correlations.
    
    Args:
        BaseFeatureMap: The base feature map class from which this class is derived.
    """

    def __init__(self, n_qubits: int, layers: int = 3, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, gap: int = 7) -> None:
        """Initialize the Overlapping Data Re-uploading Map feature map.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit.
            layers (int, optional): Number of data re-uploading layers. Defaults to 3.
            alpha (float, optional): Scaling coefficient for the RY gate. Defaults to 1.0.
            beta (float, optional): Scaling coefficient for the RZ gate. Defaults to 1.0.
            gamma (float, optional): Scaling coefficient for the RX gate. Defaults to 1.0.
            gap (int, optional): Gap parameter for the cyclic mapping function to induce overlapping assignments. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.gap: int = gap

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the Overlapping Data Re-uploading Map feature map.

        The circuit consists of multiple layers. In each layer, input features from an 80-dimensional vector are
        cyclically mapped onto the qubits using a helper mapping function. Each qubit is subjected to three rotation
        gates (RX, RY, and RZ) where the rotation angle is computed as a fixed scaling coefficient multiplied by the
        corresponding feature entry. After the rotations, an entanglement layer is applied with an alternating pattern:
        a ring configuration in even layers and a staircase configuration in odd layers.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Helper function to compute a cyclic mapping index for feature assignment
        def map_index(layer: int, qubit: int, rot: int) -> int:
            # This mapping function ensures overlapping data assignments across qubits and layers
            return (layer * self.gap + qubit + rot) % x.shape[0]

        # Loop over each re-uploading layer
        for layer in range(self.layers):
            # Apply rotational encoding to each qubit
            for qubit in range(self.n_qubits):
                # Compute rotation angles for RX, RY, and RZ gates
                angle_rx: float = self.gamma * x[map_index(layer, qubit, 0)]
                angle_ry: float = self.alpha * x[map_index(layer, qubit, 1)]
                angle_rz: float = self.beta * x[map_index(layer, qubit, 2)]

                # Apply the sequential rotation gates on the current qubit
                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Alternate entanglement configurations based on layer parity
            if layer % 2 == 0:
                # Ring configuration: each qubit entangles with its next neighbor in a circular manner
                for qubit in range(self.n_qubits):
                    target = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])
            else:
                # Staircase configuration: entangle adjacent pairs linearly
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
