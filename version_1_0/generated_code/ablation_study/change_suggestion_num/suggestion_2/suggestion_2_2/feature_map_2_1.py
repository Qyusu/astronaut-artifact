import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map implementing Two-Layer Interleaved Encoding with Intermediate and Global Entanglement.

    This feature map divides the input 80-dimensional vector into two groups of 40 features.
    The first group is encoded using rotations with axes [Rx, Ry, Rz, Rx] per qubit for 4 features.
    An intermediate local entanglement layer applies a nearest-neighbor ring of CNOT gates.
    The second group is encoded using rotations with axes [Ry, Rz, Rx, Ry] per qubit for 4 features.
    Finally, a global entanglement layer is applied via a complete graph of CZ gates among all qubits.
    """
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): number of qubits
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map using two-layer interleaved encoding.

        The input data is an 80-dimensional sample of PCA-reduced MNIST data.
        The first half (first 40 features) is encoded using a rotation sequence [Rx, Ry, Rz, Rx] on each qubit.
        A nearest-neighbor CNOT ring introduces local entanglement, followed by a second rotation
        layer using a different rotation sequence [Ry, Rz, Rx, Ry] based on the remaining 40 features.
        Finally, a complete graph of CZ gates is applied to induce global entanglement.

        Args:
            x (np.ndarray): input data, shape (80,).
        """
        # First rotation layer: encode the first 40 features using rotation order: Rx, Ry, Rz, Rx
        for q in range(self.n_qubits):
            base_idx = 4 * q  # Start index for features for qubit q
            qml.RX(phi=np.pi * x[base_idx + 0], wires=[q])
            qml.RY(phi=np.pi * x[base_idx + 1], wires=[q])
            qml.RZ(phi=np.pi * x[base_idx + 2], wires=[q])
            qml.RX(phi=np.pi * x[base_idx + 3], wires=[q])
        
        # Intermediate local entanglement: apply a nearest-neighbor ring of CNOT gates
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # Second rotation layer: encode the second 40 features using rotation order: Ry, Rz, Rx, Ry
        for q in range(self.n_qubits):
            base_idx = 40 + 4 * q  # Start index for the second group of features
            qml.RY(phi=np.pi * x[base_idx + 0], wires=[q])
            qml.RZ(phi=np.pi * x[base_idx + 1], wires=[q])
            qml.RX(phi=np.pi * x[base_idx + 2], wires=[q])
            qml.RY(phi=np.pi * x[base_idx + 3], wires=[q])
        
        # Global entanglement: apply a complete graph of CZ gates among all pairs of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
