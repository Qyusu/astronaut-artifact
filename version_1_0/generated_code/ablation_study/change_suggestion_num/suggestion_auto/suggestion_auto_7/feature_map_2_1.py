import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added below if necessary.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Modular Dual-Entanglement Feature Map.

    This feature map divides an 80-dimensional normalized input vector into eight sequential
    blocks of 10 features each. For each block, features are scaled with a fixed predetermined
    scaling factor and encoded via single-qubit RY rotations. A fixed intra‑block entanglement
    is established using a CNOT ladder. Then, after every two blocks, an inter‑block entanglement
    layer is applied via CZ gates across a fixed pattern, reinforcing global correlations.

    In practical implementations on noisy devices, error mitigation strategies like Bit Flip
    Tolerance (BFT) could be integrated.
    
    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int, scaling_factors: np.ndarray = None) -> None:
        """Initialize the Seed feature map class.
        
        Args:
            n_qubits (int): Number of qubits. (For this design, a 10-qubit device is assumed.)
            scaling_factors (np.ndarray, optional): A fixed array of 8 scaling factors, one for each block.
                If None, defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Set predetermined scaling factors for each of the 8 blocks (default = 1.0 for each block)
        if scaling_factors is None:
            self.scaling_factors = np.ones(8)
        else:
            if len(scaling_factors) != 8:
                raise ValueError("scaling_factors must be an array of length 8.")
            self.scaling_factors = scaling_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Modular Dual-Entanglement Feature Map.
        
        The 80 input features (from a PCA-reduced MNIST sample) are divided into 8 blocks of 10.
        For each block, the features are scaled by a fixed factor and encoded via RY rotations onto the
        10 available qubits. A fixed intra‑block CNOT ladder is applied to entangle qubits locally.
        Then, an inter‑block entanglement layer using CZ gates is applied after every two blocks, which
        couples the two sets of rotations and reinforces global correlations.
        
        Args:
            x (np.ndarray): Input vector with shape (80,).
        """
        # Check that the input has 80 features
        if x.shape[0] != 80:
            raise ValueError("Input feature vector x must have 80 features.")

        # There are 8 blocks (each of 10 features), processed in 4 pairs
        for m in range(4):
            # Determine the block indices for the current pair (0-indexed):
            # Block odd corresponds to 2*m and block even to 2*m + 1
            block_index_odd = 2 * m      # corresponds to features [10*(2*m) : 10*(2*m)+10]
            block_index_even = 2 * m + 1   # corresponds to features [10*(2*m+1) : 10*(2*m+1)+10]
            
            # ----- Intra-block operations for the odd block -----
            start_idx = 10 * block_index_odd
            # Apply single-qubit RY rotations for each of the 10 features in the odd block
            for i in range(10):
                angle = self.scaling_factors[block_index_odd] * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply a fixed CNOT ladder to entangle qubits within the odd block
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                
            # ----- Intra-block operations for the even block -----
            start_idx = 10 * block_index_even
            # Apply single-qubit RY rotations for each of the 10 features in the even block
            for i in range(10):
                angle = self.scaling_factors[block_index_even] * x[start_idx + i]
                qml.RY(phi=angle, wires=[i])
            
            # Apply a fixed CNOT ladder to entangle qubits within the even block
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                
            # ----- Inter-block entanglement -----
            # Apply CZ gates to couple the two blocks and reinforce global feature correlations.
            # Here we use a fixed pattern that couples the first half of the qubits (wires 0-4)
            # with the second half (wires 5-9).
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + (self.n_qubits // 2)])
                
            # ----- Optional: Error Mitigation Placeholder -----
            # Insert identity operations as placeholders for Bit Flip Tolerance (BFT) strategies.
            for i in range(self.n_qubits):
                qml.Identity(wires=[i])

        # End of feature map circuit construction
