import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ModularBlockEncodingCyclicEntanglement(BaseFeatureMap):
    """Modular Block Encoding with Cyclic Entanglement feature map.

    This approach segments an 80-dimensional input into 10 blocks of 8 features each.
    Each block is encoded on a separate qubit using a fixed alternating series of rotations:
    Rz for odd-indexed features and Rx for even-indexed features (1-based indexing).
    After local encoding, a cyclic entanglement layer is applied using a ring of CNOT gates, 
    and this entanglement layer can be repeated d times, where d is the entanglement depth.

    The final state is given by:
    |Φ(x)⟩ = [U_ent]^d ( ⨂_{i=1}^{10} ∏_{j=1}^{8} R_{axis(j)}(π·x_{8(i-1)+j}) ) |0⟩^(⊗10),
    where axis(j) = { Z if j is odd, X if j is even } and d ≥ 1.
    """
    
    def __init__(self, n_qubits: int = 10, d: int = 1) -> None:
        """Initialize the Modular Block Encoding with Cyclic Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            d (int, optional): The entanglement depth (number of cyclic entanglement rounds). Default is 1.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.d: int = d if d >= 1 else 1
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.
        
        The 80-dimensional input data is divided into 10 blocks of 8 features each.
        For each qubit (assigned one block), an alternating sequence of rotations is applied:
        Rz(π * feature) for features at odd positions (1, 3, 5, 7) and Rx(π * feature) for
        features at even positions (2, 4, 6, 8). After local encoding,
        a cyclic entanglement is applied by connecting each qubit to its neighbor with a CNOT gate,
        forming a ring that wraps from the last qubit back to the first. This entanglement layer
        is repeated for d rounds.
        
        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        # Validate the input dimension
        if len(x) != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")
        
        # Define block size assuming 10 blocks for 80 features
        block_size = 8
        
        # Local encoding: apply rotations on each qubit using its corresponding block of features
        for qubit in range(self.n_qubits):
            start_index = qubit * block_size
            end_index = start_index + block_size
            block_features = x[start_index:end_index]
            
            # Apply alternating rotations on the corresponding qubit
            for i, feature in enumerate(block_features):
                angle = np.pi * feature
                if i % 2 == 0:
                    # For 1-based odd index (i+1 odd): use Rz gate
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    # For 1-based even index: use Rx gate
                    qml.RX(phi=angle, wires=[qubit])
        
        # Apply cyclic entanglement using a ring of CNOT gates
        for _ in range(self.d):
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
