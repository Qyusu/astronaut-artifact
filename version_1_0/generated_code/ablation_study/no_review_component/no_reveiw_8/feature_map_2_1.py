import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# The Hierarchical Block-Interleaved Feature Map V2 partitions an 80-dimensional input
# into groups that are applied to each qubit and encodes the features via a two-layer
# rotation pattern, followed by a two-stage entanglement structure (local and global ring).


class SeedFeatureMap(BaseFeatureMap):
    """Hierarchical Block-Interleaved Feature Map V2.

    This feature map partitions an 80-dimensional (PCA-reduced) input into groups that are
    mapped to each qubit. For each qubit (block), the first rotation layer applies rotations with
    angles π*x using RZ for odd-indexed features and RY for even-indexed features. A second rotation
    layer is then applied using RX for odd-indexed and RZ for even-indexed features. 
    This is followed by a local entanglement layer (pairwise CNOT between adjacent qubits) and a
    global ring entanglement layer (CNOTs connecting each qubit to its neighbor modulo the number of
    qubits). Note: The input x is assumed to be an 80-dimensional vector where each component is in [0.0, 1.0].

    The design is modular and independent of the number of qubits provided that the number of qubits
    is an exact divisor of 80. For example, with 10 qubits, each qubit encodes 8 features.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Hierarchical Block-Interleaved Feature Map V2.

        Args:
            n_qubits (int): Number of qubits. Must be a divisor of 80.
            scale (float, optional): Scaling factor for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

        if 80 % n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 (received n_qubits={} which gives a non-integer number of features per qubit).".format(n_qubits))
        # Number of features assigned to each qubit
        self.features_per_qubit: int = 80 // n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Hierarchical Block-Interleaved Feature Map V2.

        The circuit applies two layers of single-qubit rotations on each qubit based on its assigned block of features:
          - First rotation layer U^1: Applies RZ for odd-indexed features and RY for even-indexed features.
          - Second rotation layer U^2: Applies RX for odd-indexed features and RZ for even-indexed features.
        Subsequently, the circuit applies a local entanglement layer with CNOT gates between neighboring qubits,
        followed by a global ring entanglement layer that couples each qubit with its neighbor in a closed chain.

        Args:
            x (np.ndarray): Input data sample of shape (80,).
        """
        # Map the 80 features, partitioned equally among qubits
        for q in range(self.n_qubits):
            start = q * self.features_per_qubit
            end = start + self.features_per_qubit
            
            # First rotation layer U^1 for qubit q
            # For each feature in the block, apply a rotation determined by π * feature_value
            # Odd-indexed feature (1-indexed: k=1,3,5,...) uses RZ; even-indexed (k=2,4,6,...) uses RY
            for k in range(self.features_per_qubit):
                angle = self.scale * x[start + k]
                if k % 2 == 0:  # k+1 is odd -> use RZ
                    qml.RZ(phi=angle, wires=[q])
                else:           # k+1 is even -> use RY
                    qml.RY(phi=angle, wires=[q])
            
            # Second rotation layer U^2 for qubit q
            # Complementary rotation: odd-indexed features use RX; even-indexed features use RZ
            for k in range(self.features_per_qubit):
                angle = self.scale * x[start + k]
                if k % 2 == 0:  # k+1 is odd -> use RX
                    qml.RX(phi=angle, wires=[q])
                else:           # k+1 is even -> use RZ
                    qml.RZ(phi=angle, wires=[q])
        
        # Local entanglement layer: Apply CNOT gates between each pair of neighboring qubits
        for q in range(self.n_qubits - 1):
            qml.CNOT(wires=[q, q + 1])
        
        # Global ring entanglement layer: Each qubit is coupled with its neighbor in a closed loop
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + 1) % self.n_qubits])
