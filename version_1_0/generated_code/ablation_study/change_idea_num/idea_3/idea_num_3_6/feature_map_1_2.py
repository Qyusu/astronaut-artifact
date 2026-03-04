import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class BiaxialEmbeddedFeatureMap(BaseFeatureMap):
    """Biaxial Embedded Feature Map with Parallel Entanglement.

    This feature map encodes an 80-dimensional input into a quantum circuit by splitting the input into 4 layers,
    each containing 20 features. In each layer, every one of the 10 qubits undergoes two sequential rotations:
    first an RX rotation with an angle determined by one feature, followed by an RY rotation based on the next feature.
    After these rotations, a parallel entanglement operation is applied using pairwise CNOT gates connecting the qubits.

    The overall unitary is given by:
        U(x) = \prod_{l=0}^{3} \Bigg[ E_{parallel} \cdot \bigotimes_{j=0}^{9} \Big( R_y(\pi\, x_{20l+2j+1})\; R_x(\pi\, x_{20l+2j}) \Big) \Bigg],
    ensuring that K(x,x') = |⟨Φ(x)|Φ(x')⟩|^2.

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        scaling_factor (float): Factor to scale the input features for rotations (default is π).
        num_layers (int): Number of layers (default is 4, such that 4 * 10 * 2 = 80 features are used).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 4) -> None:
        """Initialize the Biaxial Embedded Feature Map.

        Args:
            n_qubits (int): Number of qubits (default 10).
            scaling_factor (float): Scale factor for the input features (default π).
            num_layers (int): Number of layers (default 4, corresponding to 80 features when using 10 qubits and 2 rotations per qubit).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit representing the Biaxial Embedded Feature Map.

        The 80-dimensional input feature vector is divided into 4 layers. In each layer, every qubit undergoes two sequential rotations:
        an RX rotation followed by an RY rotation. The rotation angles are computed as scaling_factor multiplied by the corresponding
        feature value. Following the single-qubit rotations, a parallel entanglement operation is applied using pairwise CNOT gates
        (e.g., qubit 0 with 1, 2 with 3, etc.) to establish inter-qubit correlations.

        Args:
            x (np.ndarray): Input feature array of shape (80,).
        """
        # Total features needed = num_layers * n_qubits * 2
        required_length = self.num_layers * self.n_qubits * 2
        if len(x) < required_length:
            raise ValueError(f"Input feature vector must have at least {required_length} features, got {len(x)}.")

        # Process each of the layers
        for layer in range(self.num_layers):
            # Apply sequential RX and RY rotations on each qubit
            for qubit in range(self.n_qubits):
                index_rx = layer * (self.n_qubits * 2) + 2 * qubit
                index_ry = index_rx + 1
                angle_rx = self.scaling_factor * x[index_rx]
                angle_ry = self.scaling_factor * x[index_ry]
                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply parallel (pairwise) entanglement using CNOT gates
            for qubit in range(0, self.n_qubits, 2):
                if qubit + 1 < self.n_qubits:
                    qml.CNOT(wires=[qubit, qubit + 1])
