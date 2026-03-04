import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed


class DualStageRoundRobinFeatureMap(BaseFeatureMap):
    """Dual-Stage Round-Robin Feature Map class.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum state using a dual-stage 
    entanglement scheme. The 80 features are partitioned into 8 layers via a round-robin permutation. 
    For each layer l (l=0,...,7) and for each qubit j (j=0,...,9), the qubit is encoded with the feature x_{8*j+l} 
    using two sequential rotations: a R_Z rotation followed by a R_X rotation with an angle scaled by π.
    After the local rotations, a circular entangler is applied by linking each qubit with its neighbor in a ring, 
    followed by a star-pattern entangler where a designated hub qubit (default qubit 0) is connected to all other qubits.
    This dual-stage entanglement helps establish robust local and global correlations, mitigating noise in NISQ devices.
    
    Note: This implementation assumes that the total number of features equals n_qubits * n_layers. For a 10-qubit 
    system with an 80-dimensional input, n_layers should be set to 8.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, hub: int = 0, rotation_scale: float = np.pi) -> None:
        """
        Initialize the DualStageRoundRobinFeatureMap.

        Args:
            n_qubits (int): Number of qubits.
            n_layers (int, optional): Number of layers (round-robin partitions). Default is 8.
            hub (int, optional): The hub qubit used in the star entanglement. Default is 0.
            rotation_scale (float, optional): Scale factor for rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.rotation_scale: float = rotation_scale

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dual-Stage Round-Robin Feature Map.

        The input x is assumed to be an 80-dimensional vector (for a 10-qubit system with 8 layers),
        where the feature for the j-th qubit in layer l is given by x[8*j + l]. For every layer, the circuit
        applies the following operations:
          1. Local rotations on each qubit using R_Z and R_X gates with angles π*x.
          2. A circular entangler linking each qubit to its nearest neighbor in a ring via CNOT gates.
          3. A star entangler linking a designated hub qubit to all other qubits via CNOT gates.

        Args:
            x (np.ndarray): Input data array with shape (n_qubits * n_layers,). For a 10-qubit system, this should be (80,).
        """
        # Check that the input dimension matches the expected size
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected {expected_dim}.")

        # Loop over each layer in the round-robin scheme
        for l in range(self.n_layers):
            # Local rotations: for each qubit, assign feature x[8*j + l] and apply R_Z then R_X rotations
            for j in range(self.n_qubits):
                index = j * self.n_layers + l  # feature index corresponding to qubit j in layer l
                feature = x[index]
                qml.RZ(phi=self.rotation_scale * feature, wires=[j])
                qml.RX(phi=self.rotation_scale * feature, wires=[j])
            
            # Circular entangler: connect qubit j to its neighbor (j+1 modulo n_qubits) using CNOT
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Star-pattern entangler: use the hub qubit to entangle with all other qubits
            for j in range(1, self.n_qubits):
                qml.CNOT(wires=[self.hub, j])
