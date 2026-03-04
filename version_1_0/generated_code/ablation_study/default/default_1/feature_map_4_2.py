import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class AlternatingNonCommutingCompositeBlockMapWithSupplementalEntanglement(BaseFeatureMap):
    """Alternating Non-Commuting Composite Block Map with Supplemental Entanglement

    This feature map encodes an 80-dimensional input by dividing it into 10 disjoint blocks, each containing 8 features,
    where each block exclusively controls one qubit in a 10-qubit system. For each block, an alternating non-commuting
    rotation sequence is applied:
      - For the first four features of the block, the rotations are applied in the order: RX, RY, RZ, RX.
      - For the remaining four features, the rotations follow the order: RY, RZ, RX, RY.
    Each rotation is implemented as R(2π · s · x), where s is a fixed scaling parameter (default 1.0) that can be tuned offline
    to normalize the input and enhance robustness of the mapping.

    After the local encoding through these rotations, an enhanced ladder entangler is applied. This entangler employs a
    conventional ladder configuration connecting adjacent qubits and is augmented with fixed supplemental links connecting
    qubit q with qubit q+2. The overall unitary transformation U(x) defined by this circuit is used to compute the kernel
    via K(x, x') = |⟨0| U†(x') U(x) |0⟩|².

    Args:
        BaseFeatureMap: Base feature map class.
    """
    
    def __init__(self, n_qubits: int = 10, block_size: int = 8, scaling: float = 1.0) -> None:
        """Initialize the Alternating Non-Commuting Composite Block Map with Supplemental Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block. With 10 qubits, the total number of features is n_qubits * block_size (default 80).
            scaling (float, optional): Scaling parameter s for the rotation angles. The rotation angle is computed as 2π * s * x. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.block_size: int = block_size
        self.total_features: int = self.n_qubits * self.block_size  # Expected to be 80
        # The effective scaling factor multiplies the normalized input: angle = 2π * scaling * x
        self.scaling: float = 2 * np.pi * scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Non-Commuting Composite Block Map with Supplemental Entanglement.

        The circuit works in two main stages:
          1. Local Block Encoding:
             The 80-dimensional input is partitioned into 10 blocks of 8 features each. For each qubit, the first 4 features
             are used to apply rotations in the order: RX, RY, RZ, RX; the next 4 features apply rotations in the order: RY, RZ, RX, RY.
             Each rotation uses an angle = 2π * scaling * (feature value).
          2. Enhanced Ladder Entangler:
             First, a conventional ladder entangler is applied using CNOT gates between adjacent qubits (divided in two tiers),
             and then supplemental entangling links are added connecting qubits q and q+2 to capture semi-global correlations.

        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Stage 1: Local Block Encoding
        # Define rotation sequences for the two halves of each block
        first_sequence = ['RX', 'RY', 'RZ', 'RX']
        second_sequence = ['RY', 'RZ', 'RX', 'RY']
        
        for qubit in range(self.n_qubits):
            block_start = qubit * self.block_size
            block_end = block_start + self.block_size
            block = x[block_start:block_end]
            
            # Apply rotations for the first four features
            for i in range(4):
                angle = self.scaling * block[i]
                if first_sequence[i] == 'RX':
                    qml.RX(phi=angle, wires=[qubit])
                elif first_sequence[i] == 'RY':
                    qml.RY(phi=angle, wires=[qubit])
                elif first_sequence[i] == 'RZ':
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply rotations for the next four features
            for i in range(4, 8):
                angle = self.scaling * block[i]
                # The index for second sequence is i-4
                if second_sequence[i - 4] == 'RX':
                    qml.RX(phi=angle, wires=[qubit])
                elif second_sequence[i - 4] == 'RY':
                    qml.RY(phi=angle, wires=[qubit])
                elif second_sequence[i - 4] == 'RZ':
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Stage 2: Enhanced Ladder Entangler
        # Standard ladder entangler using two tiers
        # Tier 1: Connect adjacent qubits for even indices
        for qubit in range(0, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
        # Tier 2: Connect adjacent qubits for odd indices
        for qubit in range(1, self.n_qubits - 1, 2):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # Supplemental entangling links: Connect qubits that are separated by one intermediate qubit (q and q+2)
        for qubit in range(0, self.n_qubits - 2):
            qml.CNOT(wires=[qubit, qubit + 2])
